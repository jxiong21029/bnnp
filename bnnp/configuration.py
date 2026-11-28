import argparse
import functools
import json
import os
from collections.abc import Callable
from typing import get_type_hints

from pydantic import BaseModel, TypeAdapter, ValidationError


def _parse_value(validate: Callable, value_str: str):
    """validate() applied to a command-line value."""
    if value_str.lower() == "none":
        return validate(None)
    # Keep scalar/string overrides intact; decode JSON when the field cannot
    # accept a string (e.g. a list, tuple, dict, or nested model).
    try:
        return validate(value_str)
    except ValidationError as exc:
        try:
            value = json.loads(value_str)
        except json.JSONDecodeError:
            raise exc from None
        return validate(value)


def _resolve(config, key: str):
    """The object holding the option at a dotted key, the option's name, and its annotation."""
    cur = config
    *prefix, final_key = key.split(".")
    for k in prefix:
        if not hasattr(cur, k):
            raise AttributeError(f"{type(cur)} has no config option {k!r}")
        cur = getattr(cur, k)
    hints = get_type_hints(type(cur), include_extras=True)
    if final_key not in hints or (
        isinstance(cur, BaseModel) and final_key not in type(cur).model_fields
    ):
        raise AttributeError(f"{type(cur)} has no config option {final_key!r}")
    return cur, final_key, hints[final_key]


def _set_override(config, key, value, annotation):
    if isinstance(config, BaseModel):
        if config.model_config.get("frozen"):
            setattr(config, key, value)  # Preserve Pydantic's frozen-instance error.
        # Validate once with field/model validators, even without validate_assignment.
        config.__pydantic_validator__.validate_assignment(config, key, value)
    else:
        setattr(config, key, TypeAdapter(annotation).validate_python(value))


def _apply_overrides(config: BaseModel, overrides: list[list[str]]) -> BaseModel:
    """
    Writes every override into config's data and validates the result once, so validators that
    relate several options see only the final values, whatever order the overrides came in.
    """
    data = config.model_dump(round_trip=True)
    for key, value_str in overrides:
        cur, final_key, annotation = _resolve(config, key)
        if isinstance(cur, BaseModel) and (
            cur.model_config.get("frozen") or type(cur).model_fields[final_key].frozen
        ):
            setattr(cur, final_key, value_str)  # Raises Pydantic's frozen error.
        adapter = TypeAdapter(annotation)
        value = _parse_value(adapter.validate_python, value_str)

        parent = data
        for k in key.split(".")[:-1]:
            if not isinstance(parent.get(k), dict):
                raise TypeError(
                    f"can't override {key!r}: an earlier override set {k!r} to {parent.get(k)!r}"
                )
            parent = parent[k]
        # Plain data, so later dotted overrides can descend into a replaced nested config.
        parent[final_key] = adapter.dump_python(value, round_trip=True)
    return type(config).model_validate(data)


def parse_config(main: Callable):
    @functools.wraps(main)
    def wrapped_main():
        main_hints = get_type_hints(main)
        main_hints.pop("return", None)
        if len(main_hints) == 0:
            raise ValueError("config argument in main() must be type annotated")
        if len(main_hints) > 1:
            raise ValueError("expected main() function to take only one argument")
        try:
            config = next(iter(main_hints.values()))()
        except Exception as e:
            raise ValueError("failed to initialize default config") from e

        parser = argparse.ArgumentParser()
        parser.add_argument("overrides", nargs="*")
        args = parser.parse_args()

        overrides = [override.split("=", 1) for override in args.overrides]
        if isinstance(config, BaseModel):
            config = _apply_overrides(config, overrides)
        else:
            for key, value_str in overrides:
                cur, final_key, annotation = _resolve(config, key)
                set_value = functools.partial(_set_override, cur, final_key, annotation=annotation)
                _parse_value(set_value, value_str)

        if len(overrides) > 0 and int(os.environ.get("RANK", "0")) == 0:
            casted_overrides = [
                f"{key}={functools.reduce(getattr, key.split('.'), config)}" for key, _ in overrides
            ]
            print(f"running with overrides: {' '.join(casted_overrides)}")

        return main(config)

    return wrapped_main

from __future__ import annotations

from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin

import yaml

from core.config.base import ExperimentConfig

T = TypeVar("T")


def _convert_value(expected_type: Any, value: Any) -> Any:
    if is_dataclass(expected_type):
        return _build_dataclass(expected_type, value)

    origin = get_origin(expected_type)
    if origin is None:
        return value

    # Keep v1 conversion intentionally small. Most fields are plain scalars.
    if origin in (list, tuple):
        inner_type = get_args(expected_type)[0]
        return [_convert_value(inner_type, item) for item in value]

    return value


def _build_dataclass(cls: type[T], payload: dict[str, Any]) -> T:
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping for {cls.__name__}, got {type(payload).__name__}")

    known_fields = {field.name: field for field in fields(cls)}
    unknown_fields = set(payload) - set(known_fields)
    if unknown_fields:
        joined = ", ".join(sorted(unknown_fields))
        raise ValueError(f"Unknown fields for {cls.__name__}: {joined}")

    values: dict[str, Any] = {}
    for name, field_info in known_fields.items():
        if name in payload:
            values[name] = _convert_value(field_info.type, payload[name])
            continue

        if field_info.default is not MISSING or field_info.default_factory is not MISSING:
            continue

        raise ValueError(f"Missing required field '{name}' for {cls.__name__}")

    return cls(**values)


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    if not isinstance(payload, dict):
        raise TypeError(f"Config at {path} must be a mapping at the top level.")

    required_sections = {"experiment_name", "data", "model"}
    missing = required_sections - set(payload)
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"Config at {path} is missing required sections: {joined}")

    return _build_dataclass(ExperimentConfig, payload)

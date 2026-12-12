"""Decode structured records without silently changing ambiguous values."""

import json
import math


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _finite_number(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def strict_decoder() -> json.JSONDecoder:
    # parse_constant catches Python's NaN/Infinity extensions; parse_float also
    # catches overflow in otherwise valid literals such as 1e999. Leave ints exact.
    return json.JSONDecoder(
        object_pairs_hook=_unique_fields, parse_constant=_finite_number, parse_float=_finite_number
    )

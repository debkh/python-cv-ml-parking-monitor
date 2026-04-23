from __future__ import annotations


def parse_input_source(raw: str) -> int | str:
    if raw.isdigit():
        return int(raw)
    return raw

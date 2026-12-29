"""Resolve values supplied privately by a researcher, outside the publication tree."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re

MARKER = re.compile(r'\{\{(PRIVATE_VALUE_\d+)\}\}')


@lru_cache(maxsize=1)
def _values():
    filename = os.environ.get('TRBD_PRIVATE_CONFIG')
    if not filename:
        raise RuntimeError('Set TRBD_PRIVATE_CONFIG to a private values JSON file outside this repository.')
    values = json.loads(Path(filename).read_text())
    if not isinstance(values, dict):
        raise ValueError('Private configuration must be a JSON object.')
    return values


def resolve(text):
    """Substitute private placeholders without changing study calculations."""
    def replace(match):
        name = match.group(1)
        value = _values().get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f'Private configuration is missing {name}.')
        return value
    return MARKER.sub(replace, text)

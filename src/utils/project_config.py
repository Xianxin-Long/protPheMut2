"""Read JSON settings used by the project scripts."""

import json
from pathlib import Path


def load_config(name: str | Path) -> dict:
    """Read settings from a named project configuration or a JSON path.

    Args:
        name: Project config name such as "prep", or a path to a JSON file.

    Returns:
        The settings in the requested file.
    """
    if isinstance(name, str) and not Path(name).suffix:
        path = Path(__file__).resolve().parents[2] / "config" / f"{name}.json"
    else:
        path = Path(name)
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)

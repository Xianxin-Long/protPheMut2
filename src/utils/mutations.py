"""Read the one-based substitutions shared by the feature encoders."""

from pathlib import Path


def read_mutations(path: str | Path) -> list[dict]:
    """Read the substitution column in file order, ignoring the first field."""
    records = []
    with open(path) as handle:
        for line in handle:
            _, mutation = line.split()
            records.append({
                "mutation": mutation,
                "wt": mutation[0],
                "position": int(mutation[1:-1]),
                "mut": mutation[-1],
            })
    return records

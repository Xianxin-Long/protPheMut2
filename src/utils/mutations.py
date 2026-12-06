"""Read the one-based substitutions shared by the feature encoders."""

from pathlib import Path


def read_mutations(path: str | Path) -> list[dict]:
    """Reads single amino acid substitutions in file order.

    Args:
        path: Text file with two whitespace-separated fields per line. The
            first field is ignored. The second specifies a substitution such
            as A12V, where 12 is the one-based residue position.

    Returns:
        A list of records in input order. Each record contains the original
        substitution string (mutation), wild-type residue (wt), integer
        residue position (position), and mutant residue (mut).

    Raises:
        ValueError: If a line does not have exactly two fields or the residue
            position cannot be parsed as an integer.
    """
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

"""Read substitutions and resolve PDB author sites into MSA query positions."""

from collections.abc import Iterable, Mapping
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.utils.struct_chains import ChainSequence

MutationInput = str | Path | Iterable[Mapping]
_AUTHOR_SUBSTITUTION = re.compile(r"([A-Z])(-?[0-9]+)([A-Za-z]?)([A-Z])")


def read_mutations(path_or_records: MutationInput, *, target: "ChainSequence | None" = None) -> list[dict]:
    """Read a two-column mutation file or copy already parsed records in order.

    With a target chain, the numeric part is a PDB author residue number,
    optionally followed by an insertion code (e.g. I13AV). The resulting
    position is one-based in the query sequence, or None for an unresolved
    site or WT mismatch. Without a target, plain numeric positions are
    one-based sequence indices and author sites with insertion codes stay
    unresolved. Each encoder receives its own copy of the records.

    Args:
        path_or_records: File with a label and substitution per line, or an
            iterable of previously parsed mutation records.
        target: Optional target chain used to resolve author sites in a file.

    Returns:
        A list of mutation dictionaries in input order. For file input,
        supplying a target also preserves the label, author residue number,
        and insertion code. Preparsed records are shallow-copied.

    Raises:
        ValueError: A file row lacks the two required fields or contains an
            invalid substitution.
    """
    if not isinstance(path_or_records, (str, Path)):
        return [dict(record) for record in path_or_records]

    records = []
    with open(path_or_records, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"{path_or_records}:{line_number}: expected a label and a substitution")
            label, mutation = fields
            match = _AUTHOR_SUBSTITUTION.fullmatch(mutation)
            if match is None:
                raise ValueError(f"{path_or_records}:{line_number}: invalid PDB substitution {mutation!r}")
            wt, number, insertion, mut = match.groups()
            author_number = int(number)
            record = {"mutation": mutation, "wt": wt, "mut": mut}
            if target is None:
                record["position"] = None if insertion else author_number
            else:
                position = target.query_position(author_number, insertion)
                if position is not None and target.sequence[position - 1] != wt:
                    position = None
                record.update(label=label, author_number=author_number, insertion_code=insertion,
                              position=position)
            records.append(record)
    return records

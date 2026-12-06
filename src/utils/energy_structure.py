"""Prepare FoldX input coordinates and map tool residue IDs to author IDs."""

import csv
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.PDBExceptions import PDBConstructionException

from src.utils.struct_chains import _protein_chain


_TOOL_CHAINS = ascii_uppercase + ascii_lowercase + digits
_BACKBONE = {"N", "CA", "C", "O"}
_MAP_FIELDS = (
    "author_chain", "author_number", "insertion_code", "ref_pos",
    "tool_chain", "tool_number", "wt", "complete_backbone", "missing_input_atoms",
)


def missing_heavy_atoms(aa, atoms):
    """List the heavy atoms missing from a standard residue.

    Args:
        aa: One-letter amino acid code.
        atoms: Atom names present in the experimental or FoldX coordinates.

    Returns:
        Missing heavy atom names in alphabetical order.
    """
    required = _BACKBONE.union(residue_atom_bond_state.get(aa, ()))
    if aa != "G":
        required.add("CB")
    return sorted(required.difference(atoms))


def _source_notes(path, is_cif):
    """Read construct annotations and explicit chain ends from the source structure.

    Args:
        path: Path to the structure file.
        is_cif: Whether the input is an mmCIF file.

    Returns:
        A pair containing the annotations and the set of chain ends. PDB
        annotations retain their original lines. Each PDB chain end is an
        (author chain, residue number, insertion code) tuple. For mmCIF,
        annotations are keyed by field name and the set of chain ends is empty.
    """
    if is_cif:
        data = MMCIF2Dict(path)
        notes = {key: values for key, values in data.items()
                 if key in {"_entity.pdbx_mutation", "_entity.pdbx_description"}
                 or key.startswith(("_struct_ref_seq_dif.", "_pdbx_struct_mod_residue."))}
        return notes, set()
    notes, ends = [], set()
    previous = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("COMPND", "SEQADV", "MODRES", "EXPDTA", "DBREF", "TITLE ")):
                notes.append(line.rstrip())
            elif line.startswith("ATOM  "):
                previous = (line[21:22], int(line[22:26]), line[26:27].strip())
            elif line.startswith("TER") and previous is not None:
                ends.add(previous)
    return notes, ends


def _tool_numbers(residues, author_chain, ends):
    """Assign distinct numbers to inserted residues and leave gaps at peptide breaks.

    Args:
        residues: Nonempty sequence of residues in structure order.
        author_chain: Author chain ID of the residues.
        ends: Set of (author chain, residue number, insertion code) tuples
            marking explicit chain ends in the source.

    Returns:
        A list of tool numbers in input order and a list of numbering gaps.
        Each gap identifies the original residues on either side.
    """
    steps, breaks = [], []
    for prev, curr in pairwise(residues):
        before = [prev.id[1], prev.id[2].strip()]
        after = [curr.id[1], curr.id[2].strip()]
        broken = ((author_chain, *before) in ends or "C" not in prev or "N" not in curr
                  or prev["C"] - curr["N"] >= 1.8)
        step = max(after[0] - before[0], 2 if broken else 1)
        steps.append(step)
        if step > 1:
            breaks.append({"before": before, "after": after})
    numbers = list(accumulate(steps, initial=max(1, residues[0].id[1])))
    if numbers[-1] > 9999:  # Compact long mmCIF author numbers for PDB output.
        numbers = list(accumulate((min(s, 2) for s in steps), initial=1))
    return numbers, breaks


def prepare_structure(
    pdb_path: Path | None, mapping_path: Path | None, group_a: tuple[str, ...],
    group_b: tuple[str, ...], folder: Path,
):
    """Write the residue map and unrepaired FoldX inputs from the first assembly model.

    If a reference site maps successfully, write the first chain of group A.
    Also write the complex when group B is specified and both groups are
    complete. The mapping CSV retains unmatched reference sites.

    Args:
        pdb_path: Path to the PDB or mmCIF assembly, or None.
        mapping_path: Optional CSV mapping reference positions to author residue
            numbers and insertion codes.
        group_a: Author chain IDs in group A. The first chain carries the
            reference sequence mapping.
        group_b: Author chain IDs in group B, or an empty tuple for no partner.
        folder: Directory for the mapping CSV and each branch's input.pdb.

    Returns:
        A mapping from reference positions to residue records, a pair of tool
        chain strings for the two groups, and structure metadata. A missing or
        unreadable source yields an empty mapping and two empty chain strings.
    """
    if pdb_path is None:
        return {}, ("", ""), {"source_structure": None}
    is_cif = pdb_path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    try:
        model = next(parser.get_structure("wt", pdb_path).get_models())
        notes, ends = _source_notes(pdb_path, is_cif)
    except (OSError, ValueError, KeyError, StopIteration, PDBConstructionException):
        return {}, ("", ""), {"source_structure": str(pdb_path)}

    chain_ids = dict(zip(group_a + group_b, _TOOL_CHAINS))
    groups = tuple("".join(chain_ids[ch] for ch in group) for group in (group_a, group_b))
    removed = [{"author_chain": ch.id, "author_number": res.id[1],
                "insertion_code": res.id[2].strip(), "name": res.resname}
               for ch in model for res in ch
               if res.id[0] != " " or res.resname not in protein_letters_3to1]
    context = {
        "source_structure": str(pdb_path.resolve()),
        "structure_sha256": sha256(pdb_path.read_bytes()).hexdigest(),
        "model": model.serial_num, "group_a": list(group_a), "group_b": list(group_b),
        "author_to_tool_chain": chain_ids, "excluded_chains": [
            ch.id for ch in model if ch.id not in chain_ids],
        "removed_residues": removed, "construct_annotations": notes,
        "chain_coverage": {}, "backbone_breaks": {}, "residue_mapping": "residue_mapping.csv",
    }
    folder.mkdir(parents=True, exist_ok=True)
    rows, selected = [], {}
    for source, tool_id in chain_ids.items():
        chain = _protein_chain(model, source, tool_id)
        if not chain:
            continue
        residues = list(chain)
        numbers, breaks = _tool_numbers(residues, source, ends)
        context["backbone_breaks"][source] = breaks
        context["chain_coverage"][source] = len(chain)
        selected[source] = Chain(tool_id)
        for residue, number in zip(residues, numbers):
            _, author_number, insertion = residue.id
            aa = protein_letters_3to1[residue.resname]
            row = {"author_chain": source, "author_number": author_number,
                   "insertion_code": insertion.strip(), "tool_chain": tool_id,
                   "tool_number": number, "wt": aa,
                   "complete_backbone": _BACKBONE.issubset(residue.child_dict),
                   "missing_input_atoms": " ".join(missing_heavy_atoms(aa, residue.child_dict))}
            rows.append(row)
            chain.detach_child(residue.id)
            residue.id = (" ", number, " ")
            selected[source].add(residue)

    sites = {}
    if mapping_path is not None and mapping_path.is_file():
        target = {(r["author_number"], r["insertion_code"]): r for r in rows
                  if r["author_chain"] == group_a[0]}
        with mapping_path.open(newline="", encoding="utf-8") as handle:
            for entry in csv.DictReader(handle):
                position = entry.get("ref_pos")
                number = entry.get("struct_resnum")
                insertion = (entry.get("insertion_code") or "").strip()
                try:
                    pos = int(position)
                    row = target[int(number), insertion]
                except (KeyError, TypeError, ValueError):
                    rows.append({"author_chain": group_a[0], "author_number": number,
                                 "insertion_code": insertion, "ref_pos": position})
                    continue
                row["ref_pos"] = pos
                sites[pos] = row
    with (folder / context["residue_mapping"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MAP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if not sites:
        return sites, groups, context

    branches = {"A": group_a[:1]}
    if group_b and selected.keys() == chain_ids.keys():
        branches["AB"] = group_a + group_b
    writer = PDBIO()
    for branch, chains in branches.items():
        structure = Model(0)
        for source in chains:
            structure.add(selected[source])
        directory = folder / branch
        directory.mkdir(exist_ok=True)
        writer.set_structure(structure)
        writer.save(str(directory / "input.pdb"))
    return sites, groups, context

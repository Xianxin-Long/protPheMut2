"""Prepare coordinate-matched FoldX inputs and a reversible residue map."""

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

from src.utils.struct_chains import _protein_chain


_TOOL_CHAINS = ascii_uppercase + ascii_lowercase + digits
_BACKBONE = {"N", "CA", "C", "O"}
_MAP_FIELDS = (
    "author_chain", "author_number", "insertion_code", "ref_pos",
    "tool_chain", "tool_number", "wt", "complete_backbone", "missing_input_atoms",
)


def missing_heavy_atoms(aa, atoms):
    """Standard residue heavy atoms absent from observed or FoldX coordinates."""
    required = _BACKBONE.union(residue_atom_bond_state.get(aa, ()))
    if aa != "G":
        required.add("CB")
    return sorted(required.difference(atoms))


def _source_notes(path, is_cif):
    """Retain construct annotations and explicit breaks supplied by the file."""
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
                previous = (line[21], int(line[22:26]), line[26].strip())
            elif line.startswith("TER") and previous is not None:
                ends.add(previous)
    return notes, ends


def _tool_numbers(residues, author_chain, ends):
    """Make insertion IDs unique and leave a gap across peptide breaks."""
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
    """Select model 1 of an assembly and write A and AB before any repair.

    The first chain of group_a carries the reference mapping. Only complete
    chain groups are exported. Each folder is a fresh run directory.
    """
    if pdb_path is None or not pdb_path.is_file():
        context = {"source_structure": str(pdb_path) if pdb_path else None}
        return {}, ("", ""), context

    chain_ids = dict(zip(group_a + group_b, _TOOL_CHAINS))
    groups = tuple("".join(chain_ids[ch] for ch in group) for group in (group_a, group_b))
    is_cif = pdb_path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    model = next(parser.get_structure("wt", pdb_path).get_models())
    notes, ends = _source_notes(pdb_path, is_cif)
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
                pos = int(entry["ref_pos"])
                number, insertion = entry["struct_resnum"], entry["insertion_code"].strip()
                row = target.get((int(number), insertion)) if number else None
                if row is None:
                    rows.append({"author_chain": group_a[0], "author_number": number,
                                 "insertion_code": insertion, "ref_pos": pos})
                else:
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

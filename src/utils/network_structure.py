"""Adapt mmCIF coordinates to the in-memory structure input accepted by NACENpy."""

from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Structure import Structure
from Bio.PDB.StructureBuilder import StructureBuilder
import numpy as np


Site = tuple[str, int, str]


def _chain_ids(chains):
    """Assign DSSP-compatible working identifiers to the assembly chains.

    Args:
        chains: Author chain IDs in input order.

    Returns:
        A mapping from author IDs to working IDs. Nonblank single-character
        ASCII IDs are retained, and other chains receive unused letters or digits.

    Raises:
        StopIteration: The available single-character replacements are exhausted.
    """
    ids = {ch: ch for ch in chains if len(ch) == 1 and ch.strip() and ch.isascii()}
    unused = (c for c in ascii_uppercase + ascii_lowercase + digits if c not in ids.values())
    for ch in chains:
        if ch not in ids:
            ids[ch] = next(unused)
    return ids


def network_input(path: str | Path) -> tuple[Path | Structure, dict[Site, Site]]:
    """Prepare the wild-type assembly for network calculation.

    Args:
        path: Path to the assembly in PDB or mmCIF format.

    Returns:
        For an mmCIF file, a structure built from the first model and a map
        from working residue addresses to author addresses for ATOM records.
        Each address contains chain ID, residue number, and insertion code.
        A PDB input yields its original path and an empty map.
    """
    path = Path(path)
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        return path, {}

    data = MMCIF2Dict(path)
    atom = {key.removeprefix("_atom_site."): value for key, value in data.items() if key.startswith("_atom_site.")}
    chains = atom["auth_asym_id"]
    numbers = atom["auth_seq_id"] if "auth_seq_id" in atom else atom["label_seq_id"]
    models = atom.get("pdbx_PDB_model_num")
    insertions = atom.get("pdbx_PDB_ins_code", [""] * len(chains))
    labels = atom.get("label_seq_id", ["."] * len(chains))
    asym_ids = atom.get("label_asym_id", chains)
    rows = [i for i, number in enumerate(numbers)
            if number not in {".", "?"} and (not models or models[i] == models[0])]
    ids = _chain_ids(dict.fromkeys(chains[i] for i in rows if atom["group_PDB"][i] == "ATOM"))
    rows = [i for i in rows if chains[i] in ids]
    authors = [(chains[i], int(numbers[i]), "" if insertions[i] in {".", "?"} else insertions[i])
               for i in rows]

    # DSSP writes a working PDB. Only compact a chain when an author residue ID
    # exceeds the PDB field widths; mutation lookup always uses the original ID.
    compact = {ch for ch, n, ins in authors if n < -999 or n > 9999 or len(ins) > 1}
    numbering = {ch: {} for ch in compact}
    structure = StructureBuilder()
    structure.init_structure("WT")
    structure.init_model(0)
    structure.init_seg(" ")
    mapping, segments, previous_label = {}, dict.fromkeys(ids, 0), {}
    previous_chain = previous_residue = None
    for i, author in zip(rows, authors):
        ch, number, insertion = author
        chain = ids[ch]
        if ch in compact:
            numbers_used = numbering[ch]
            number = numbers_used.setdefault(author, len(numbers_used) + 1)
            insertion = ""
        if chain != previous_chain:
            structure.init_chain(chain)
            previous_chain = chain
        name, group = atom["label_comp_id"][i], atom["group_PDB"][i]
        hetero = " " if group == "ATOM" else ("W" if name in {"HOH", "WAT"} else "H")
        residue = (chain, number, insertion, hetero, name)
        if residue != previous_residue:
            if group == "ATOM" or labels[i] not in {".", "?"}:
                label = int(labels[i]) if labels[i] not in {".", "?"} else None
                last_asym, last_label = previous_label.get(ch, (asym_ids[i], None))
                if last_asym != asym_ids[i] or (
                    last_label is not None and label is not None and label > last_label + 1
                ):
                    segments[ch] += 1
                previous_label[ch] = (asym_ids[i], label)
            structure.init_residue(name, hetero, number, insertion or " ")
            structure.residue.xtra["pdb_segment"] = segments[ch]
            previous_residue = residue
            if group == "ATOM":
                mapping[(chain, number, insertion)] = author
        # MMCIFParser ordinarily reduces coordinates to float32. Preserve source
        # precision for NACENpy's strict distance cutoffs and let it choose altlocs.
        xyz = np.array([atom[axis][i] for axis in ("Cartn_x", "Cartn_y", "Cartn_z")], dtype=float)
        alt, name = atom["label_alt_id"][i], atom["label_atom_id"][i]
        structure.init_atom(name, xyz, float(atom["B_iso_or_equiv"][i]), float(atom["occupancy"][i]),
                            " " if alt in {".", "?"} else alt, name, serial_number=i + 1,
                            element=atom["type_symbol"][i].upper() if "type_symbol" in atom else None)
    return structure.get_structure(), mapping

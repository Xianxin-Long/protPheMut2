"""Select observed protein heavy atoms and map reference sites to chain residues."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
import numpy as np

from scripts.residue_mapping import read_fasta_1


def unique_residue_pairs(pairs):
    """Keep residue correspondences that are unique in both directions.

    Args:
        pairs: Reference position and residue ID pairs. A missing ID is None.

    Returns:
        A mapping in input order, with None for ambiguous or missing sites.
        Identical pairs count once, including repeated unmapped records.
    """
    distinct = dict.fromkeys(pairs)
    references = Counter(pos for pos, residue in distinct)
    residues = Counter(residue for pos, residue in distinct)
    return {pos: residue if references[pos] == 1 and residues[residue] == 1 else None
            for pos, residue in distinct}


def read_author_mapping(path: str | Path) -> dict[int, tuple[int, str] | None]:
    """Read a reference-to-author map, preserving missing reference sites.

    Args:
        path: Mapping CSV produced by residue_mapping.py.

    Returns:
        Author number and insertion code per reference site, or None when the
        row is unmapped or its correspondence is ambiguous.
    """
    pairs = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                pos = int(row["ref_pos"])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                residue = int(row["struct_resnum"]), (row.get("insertion_code") or "").strip()
            except (KeyError, TypeError, ValueError):
                residue = None
            pairs.append((pos, residue))
    return unique_residue_pairs(pairs)


def mapped_residues(path: str | Path, target: Chain) -> dict[int, Residue]:
    """Map reference positions to observed residues by author number and insertion code.

    Args:
        path: Mapping CSV produced by residue_mapping.py.
        target: Target chain with the original author residue numbers.

    Returns:
        Observed target-chain residues keyed by one-based reference position.
    """
    mapped = {}
    for pos, residue in read_author_mapping(path).items():
        if residue is not None:
            number, insertion = residue
            key = (" ", number, insertion or " ")
            if key in target:
                mapped[pos] = target[key]
    return mapped


def read_optional_reference(path: str | Path | None) -> str | None:
    """Read the optional reference sequence used to verify wild-type residues.

    Args:
        path: Path to the reference FASTA, or None to skip the sequence check.

    Returns:
        The first reference sequence, or None when no path was supplied. An
        unreadable file or invalid record yields an empty string so that sites
        requiring a reference sequence can be left unscored.
    """
    if path is None:
        return None
    try:
        return read_fasta_1(path)
    except (OSError, StopIteration, ValueError):
        return ""


def _conformers(residue):
    """Yield the alternative conformers of a standard residue and their heavy atoms.

    Args:
        residue: Biopython residue, possibly with disordered identities or atoms.

    Yields:
        A sorting key, residue variant, and atom-name mapping. The key contains
        negative mean occupancy, alternate location ID, and residue name.
        Each mapping includes the atoms shared across conformers.
    """
    variants = residue.disordered_get_list() if residue.is_disordered() == 2 else [residue]
    for variant in variants:
        if variant.id[0] != " " or variant.resname not in protein_letters_3to1:
            continue
        groups = defaultdict(dict)
        for atom in variant.get_unpacked_list():
            if atom.element not in {"H", "D", "T"} and atom.occupancy != 0:
                groups[atom.altloc][atom.id] = atom
        shared = groups.pop(" ", {})
        for altloc, atoms in (groups or {" ": shared}).items():
            if atoms:
                occupancy = sum(a.occupancy for a in atoms.values()) / len(atoms)
                yield (-occupancy, altloc, variant.resname), variant, shared | atoms


def _protein_chain(model: Model, source_id: str | None, output_id: str) -> Chain:
    """Copy one observed heavy-atom conformer per standard residue in a chain.

    Args:
        model: Structure model containing the author chain.
        source_id: Author chain ID, or None to select an empty chain.
        output_id: ID to assign to the new chain.

    Returns:
        A chain retaining the original residue numbers and insertion codes.
        The highest mean occupancy wins, with ties broken by alternate location
        ID and residue name in lexical order. A missing source yields an empty chain.
    """
    chain = Chain(output_id)
    if source_id not in model:
        return chain
    for residue in model[source_id]:
        chosen = min(_conformers(residue), key=lambda item: item[0], default=None)
        if chosen is None:
            continue
        _, variant, atoms = chosen
        observed = Residue(variant.id, variant.resname, variant.segid)
        for atom in atoms.values():
            atom = atom.copy()
            atom.set_altloc(" ")
            atom.disordered_flag = 0
            observed.add(atom)
        chain.add(observed)
    return chain


def read_chains(path: Path, chain_a: str, chain_b: str | None) -> tuple[Chain, Chain]:
    """Read target and partner chains from the first model of a selected assembly.

    Args:
        path: Path to the PDB or mmCIF assembly.
        chain_a: Author ID of the target chain.
        chain_b: Author ID of the partner chain, or None.

    Returns:
        The target and partner chains, renamed A and B, with heavy-atom
        coordinates at the precision of the input file. A missing chain is empty.
    """
    is_cif = path.suffix.lower() in {".cif", ".mmcif"}
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    model = next(parser.get_structure("wt", path).get_models())
    target, partner = _protein_chain(model, chain_a, "A"), _protein_chain(model, chain_b, "B")
    # Biopython parses coordinates as float32. Recover the file precision
    # before applying the inclusive contact threshold or exporting to tools.
    if is_cif:
        cif = MMCIF2Dict(path)
        coordinates = np.array([cif[f"_atom_site.Cartn_{axis}"] for axis in "xyz"], dtype=float).T
        by_atom = dict(zip(cif["_atom_site.id"], coordinates))
    for chain in (target, partner):
        for atom in chain.get_atoms():
            if is_cif:
                atom.set_coord(by_atom[str(atom.serial_number)])
            else:
                atom.set_coord(np.round(atom.coord.astype(float), 3))
    return target, partner

"""Select the observed protein atoms shared by all structural features."""

from collections import defaultdict
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
import numpy as np


def _conformers(residue):
    """Yield each residue identity/altloc with its shared heavy atoms."""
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
    """Keep one conformer per residue: highest mean occupancy, then altloc/name."""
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
    """Read author chains of model 1 from an already selected PDB/mmCIF assembly."""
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

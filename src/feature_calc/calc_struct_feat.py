"""Encode S01–S06 on the observed coordinates of one WT structure."""

from collections.abc import Collection
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1, residue_sasa_scales
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
import numpy as np

from scripts.residue_mapping import read_fasta_1
from src.utils.mutations import read_mutations
from src.utils.struct_chains import read_chains
from src.utils.struct_geometry import contact_features
from src.utils.struct_surface import residue_asa, residue_dssp, write_cif_inputs


_FEATURES = ("S01", "S02", "S03", "S04", "S05", "S06")
# Tien et al. (2013), theoretical maxima in Å², called Wilke by Biopython.
_MAX_ASA = residue_sasa_scales["Wilke"]


def _mapped_residues(path: str | Path, target: Chain) -> dict[int, Residue]:
    """Join the residue_mapping.py CSV to observed residues by author ID."""
    mapped = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["struct_resnum"]:
                residue_id = (" ", int(row["struct_resnum"]), row["insertion_code"].strip() or " ")
                if residue_id in target:
                    mapped[int(row["ref_pos"])] = target[residue_id]
    return mapped


def _run_surface(tool, path):
    """Return available residue values, leaving a failed tool's fields missing."""
    try:
        return tool(path, "A")
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


class StructEncoder:
    """Add S01–S06 in mutation-file order using the first PDB/mmCIF model.

    Supply author chain IDs and the one-based reference-to-author mapping.
    reference_fasta optionally checks WT against the first sequence. Masked
    sites still contribute atoms to their neighbors. Partner features require
    a distinct chain B and a reliable interface.
    """

    def __init__(
        self,
        path: str | Path,
        pdb_path: str | Path | None,
        mapping_path: str | Path | None,
        *,
        chain_a: str = "A",
        chain_b: str | None = None,
        reference_fasta: str | Path | None = None,
        low_confidence_sites: Collection[int] = (),
        interface_reliable: bool = True,
    ) -> None:
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.chain_a = chain_a
        self.chain_b = chain_b
        self.reference = read_fasta_1(reference_fasta) if reference_fasta is not None else None
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace the mutation records in file order."""
        self.mutations = read_mutations(path)

    def _site_features(self):
        """Index site features by reference position and observed WT amino acid."""
        if any(path is None or not path.is_file() for path in (self.pdb_path, self.mapping_path)):
            return {}
        chain_b = self.chain_b if self.interface_reliable and self.chain_b != self.chain_a else None
        target, partner = read_chains(self.pdb_path, self.chain_a, chain_b)
        mapped = _mapped_residues(self.mapping_path, target)
        requested = {(r["position"], r["wt"]) for r in self.mutations}
        positions = {
            pos for pos, wt in requested
            if pos in mapped and pos not in self.low_confidence_sites
            and protein_letters_3to1[mapped[pos].resname] == wt
            and (self.reference is None or self.reference[pos - 1:pos] == wt)
        }
        if not positions:
            return {}

        geometry = contact_features(mapped, partner, positions)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tool_ids = write_cif_inputs(folder, target, partner)
            asa_a = _run_surface(residue_asa, folder / "A.cif")
            dssp = _run_surface(residue_dssp, folder / "A.cif")
            asa_ab = _run_surface(residue_asa, folder / "AB.cif") if partner else {}

        sites = {}
        for position in positions:
            residue = mapped[position]
            wt = protein_letters_3to1[residue.resname]
            key = tool_ids[residue.id[1], residue.id[2].strip()]
            intra, distance, cross = geometry[position]
            area = asa_a.get(key, np.nan)
            sites[position, wt] = {
                "S01": area / _MAX_ASA[residue.resname],
                "S02": dssp.get(key, np.nan),
                "S03": intra,
                "S04": area - asa_ab.get(key, np.nan),
                "S05": distance,
                "S06": cross,
            }
        return sites

    def encode(self) -> None:
        """Write S01-S06 in place in input order.

        S01 is isolated A ASA / WT maximum ASA; S02 is isolated A DSSP
        (helix, strand or coil). S03 counts A contacts more than two
        reference positions away. S04 is buried area ASA(A) - ASA(AB) in Å².
        S05 is the shortest distance to B in Å; S06 counts contacting B
        residues. Both contact counts use heavy atoms at or within 5 Å.
        """
        sites = self._site_features()
        missing = dict.fromkeys(_FEATURES, np.nan)
        for record in self.mutations:
            record.update(sites.get((record["position"], record["wt"]), missing))

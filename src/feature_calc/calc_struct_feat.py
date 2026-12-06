"""Encode S01–S06 on the observed coordinates of one WT structure."""

from collections.abc import Collection
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1, residue_sasa_scales
from Bio.PDB.PDBExceptions import PDBException
import numpy as np

from src.utils.mutations import read_mutations
from src.utils.struct_chains import mapped_residues, read_chains, read_optional_reference
from src.utils.struct_geometry import contact_features
from src.utils.struct_surface import residue_asa, residue_dssp, write_cif_inputs


_FEATURES = ("S01", "S02", "S03", "S04", "S05", "S06")
# Tien et al. (2013), theoretical maxima in Å², called Wilke by Biopython.
_MAX_ASA = residue_sasa_scales["Wilke"]


def _run_surface(tool, path):
    """Run a surface-area or secondary-structure tool and extract chain A results.

    Args:
        tool: Function that takes a structure path and a chain ID and returns
            residue-level values.
        path: Temporary mmCIF file for the isolated chain or the complex.

    Returns:
        Values keyed by temporary residue ID, or an empty dictionary if file
        access, tool execution, or parsing fails.
    """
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
        """Load mutations and configure the structure, residue map, and site filters.

        Args:
            path: Mutation file with an identifier and a substitution such as
                A42V on each line.
            pdb_path: Wild-type PDB or mmCIF file. S01–S06 are NaN if the
                structure is unavailable.
            mapping_path: CSV mapping reference positions to author residue
                numbers and insertion codes.
            chain_a: Author chain ID of the target chain carrying the mutations.
            chain_b: Author chain ID of the interaction partner. Omit for a monomer.
            reference_fasta: Optional FASTA whose first sequence is used to
                check the wild-type residue at each site.
            low_confidence_sites: One-based reference positions to label with NaN.
            interface_reliable: Whether to use the partner chain for S04–S06.
        """
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.chain_a = chain_a
        self.chain_b = chain_b
        self.reference = read_optional_reference(reference_fasta)
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace the current mutation records in file order.

        Args:
            path: Text file with an identifier and one amino acid substitution per line.
        """
        self.mutations = read_mutations(path)

    def _site_features(self):
        """Compute features for mapped sites with a matching wild-type residue.

        Returns:
            S01–S06 feature dictionaries keyed by (reference position, wild-type
            residue). The result is empty if the structure or map is unavailable
            or no requested site passes the filters.
        """
        if self.pdb_path is None or self.mapping_path is None:
            return {}
        chain_b = self.chain_b if self.interface_reliable and self.chain_b != self.chain_a else None
        try:
            target, partner = read_chains(self.pdb_path, self.chain_a, chain_b)
            mapped = mapped_residues(self.mapping_path, target)
        except (OSError, PDBException, ValueError, KeyError, StopIteration):
            return {}
        requested = {(r["position"], r["wt"]) for r in self.mutations}
        positions = {
            pos: wt for pos, wt in requested
            if pos in mapped and pos not in self.low_confidence_sites
            and protein_letters_3to1[mapped[pos].resname] == wt
            and (self.reference is None or self.reference[pos - 1:pos] == wt)
        }
        if not positions:
            return {}

        geometry = contact_features(mapped, partner, positions.keys())
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tool_ids = write_cif_inputs(folder, target, partner)
            asa_a = _run_surface(residue_asa, folder / "A.cif")
            dssp = _run_surface(residue_dssp, folder / "A.cif")
            asa_ab = _run_surface(residue_asa, folder / "AB.cif") if partner else {}

        sites = {}
        for position, wt in positions.items():
            residue = mapped[position]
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

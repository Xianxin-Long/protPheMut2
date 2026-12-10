"""Encode S01-S06 on the observed coordinates of one WT structure."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from Bio.Data.PDBData import protein_letters_3to1, residue_sasa_scales
from Bio.PDB.PDBExceptions import PDBException
import numpy as np
from scipy.spatial import cKDTree

from src.utils.mutations import MutationInput, read_mutations
from src.utils.struct_chains import ChainSequence, mapped_residues, read_chains
from src.utils.struct_geometry import contact_features
from src.utils.struct_surface import residue_asa, residue_dssp, write_cif_inputs


_FEATURES = ("S01", "S02", "S03", "S04", "S05", "S06")
# Tien et al. (2013), theoretical maxima in Å², called Wilke by Biopython.
_MAX_ASA = residue_sasa_scales["Wilke"]


def _run_surface(tool, path, **options):
    """Run a surface-area or secondary-structure tool and extract chain A results.

    Args:
        tool: Function that takes a structure path and a chain ID and returns
            residue-level values.
        path: Temporary mmCIF file for the isolated chain or the complex.
        **options: Keyword arguments for the selected calculation.

    Returns:
        Values keyed by temporary residue ID, or an empty dictionary if file
        access, tool execution, or parsing fails.
    """
    try:
        return tool(path, "A", **options)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


class StructEncoder:
    """Add S01-S06 in mutation-file order using the first PDB/mmCIF model.

    Supply author chain IDs and the one-based reference-to-author mapping.
    Partner features require a distinct chain B and a reliable interface.

    Attributes:
        mutations: Mutation records that receive S01-S06 during encoding.
        pdb_path: Wild-type structure path, or None if unavailable.
        mapping: Target sequence and its author residue identifiers.
        chain_a: Author ID of the target chain.
        chain_b: Author ID of the optional partner chain.
        interface_reliable: Whether to calculate features involving the partner.
        contact_radius: Heavy-atom contact cutoff in angstroms.
        excluded_sequence_neighbors: Sequence distance excluded from
            same-chain contact counts.
        sasa_options: Solvent probe radius and resolution passed to FreeSASA.
    """

    def __init__(
        self,
        records: MutationInput,
        pdb_path: str | Path | None,
        mapping: ChainSequence,
        *,
        chain_a: str | None = None,
        chain_b: str | None = None,
        interface_reliable: bool = True,
        contact_radius: float = 5.0,
        excluded_sequence_neighbors: int = 2,
        sasa_probe_radius: float = 1.4,
        sasa_resolution: int = 20,
    ) -> None:
        """Load mutations and configure the structure, residue map, and site filters.

        Args:
            records: Mapped mutation records or a file in author coordinates.
            pdb_path: Wild-type PDB or mmCIF file. S01-S06 are NaN if the
                structure is unavailable.
            mapping: Query sequence and its author residue identifiers.
            chain_a: Author chain ID of the target chain carrying the mutations.
            chain_b: Author chain ID of the interaction partner. Omit for a monomer.
            interface_reliable: Whether to use the partner chain for S04-S06.
            contact_radius: Maximum heavy-atom contact distance in angstroms.
            excluded_sequence_neighbors: Maximum same-chain sequence distance
                to omit from the contact count.
            sasa_probe_radius: FreeSASA solvent probe radius in angstroms.
            sasa_resolution: Number of Lee-Richards slices per atom.

        Raises:
            ValueError: If chain_a disagrees with the mapping or a mutation
                file row is malformed.
        """
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping = mapping
        if chain_a is not None and chain_a != mapping.chain_id:
            raise ValueError("The target chain must match the sequence mapping")
        self.chain_a = mapping.chain_id
        self.chain_b = chain_b
        self.interface_reliable = interface_reliable
        self.contact_radius = contact_radius
        self.excluded_sequence_neighbors = excluded_sequence_neighbors
        self.sasa_options = dict(sasa_probe_radius=sasa_probe_radius, sasa_resolution=sasa_resolution)
        self.mutations = read_mutations(records, target=mapping)

    def _site_features(self):
        """Compute features for mapped sites with a matching wild-type residue.

        Returns:
            S01-S06 feature dictionaries keyed by (reference position, wild-type
            residue). The result is empty if the structure or map is unavailable
            or no requested site passes the filters.
        """
        if self.pdb_path is None:
            return {}
        chain_b = self.chain_b if self.interface_reliable and self.chain_b != self.chain_a else None
        try:
            target, partner = read_chains(self.pdb_path, self.chain_a, chain_b)
            mapped = mapped_residues(self.mapping, target)
        except (OSError, PDBException, ValueError, KeyError, StopIteration):
            return {}
        requested = {(r["position"], r["wt"]) for r in self.mutations}
        positions = {
            pos: wt for pos, wt in requested
            if pos in mapped and protein_letters_3to1[mapped[pos].resname] == wt
            and self.mapping.sequence[pos - 1] == wt
        }
        if not positions:
            return {}

        distances = self.mapping.sequence_distances()
        geometry = contact_features(
            {distances[pos - 1]: residue for pos, residue in mapped.items()}, partner,
            {distances[pos - 1] for pos in positions}, contact_radius=self.contact_radius,
            excluded_sequence_neighbors=self.excluded_sequence_neighbors,
        )
        known_ids = {residue.id for residue in mapped.values()}
        unmapped_atoms = [atom.coord for residue in target if residue.id not in known_ids for atom in residue]
        uncertain_contacts = set()
        if unmapped_atoms:
            tree = cKDTree(unmapped_atoms)
            for pos in positions:
                nearest, _ = tree.query([atom.coord for atom in mapped[pos]])
                if nearest.min() <= self.contact_radius + 1e-12:
                    uncertain_contacts.add(pos)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tool_ids = write_cif_inputs(folder, target, partner)
            asa_a = _run_surface(residue_asa, folder / "A.cif", **self.sasa_options)
            dssp = _run_surface(residue_dssp, folder / "A.cif")
            asa_ab = _run_surface(residue_asa, folder / "AB.cif", **self.sasa_options) if partner else {}

        sites = {}
        for position, wt in positions.items():
            residue = mapped[position]
            key = tool_ids[residue.id[1], residue.id[2].strip()]
            intra, distance, cross = geometry[distances[position - 1]]
            area = asa_a.get(key, np.nan)
            sites[position, wt] = {
                "S01": area / _MAX_ASA[residue.resname],
                "S02": dssp.get(key, np.nan),
                "S03": np.nan if position in uncertain_contacts else intra,
                "S04": area - asa_ab.get(key, np.nan),
                "S05": distance,
                "S06": cross,
            }
        return sites

    def encode(self) -> None:
        """Write S01-S06 in place in input order.

        S01 is isolated A ASA divided by WT maximum ASA. S02 is isolated A
        DSSP (helix, strand or coil). S03 counts nonlocal contacts on A. S04 is
        buried area ASA(A) - ASA(AB) in Å². S05 is the shortest distance to B
        in Å. S06 counts B residues within the heavy-atom contact radius.
        """
        sites = self._site_features()
        missing = dict.fromkeys(_FEATURES, np.nan)
        for record in self.mutations:
            record.update(sites.get((record["position"], record["wt"]), missing))

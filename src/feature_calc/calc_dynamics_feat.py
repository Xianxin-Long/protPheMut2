"""Compute GNM and ANM features D01-D04 for target sites in the wild-type assembly."""

from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.PDBExceptions import PDBException
import numpy as np
from scipy.linalg import eigh

from src.utils.mutations import MutationInput, read_mutations
from src.utils.struct_chains import ChainSequence, mapped_residues, read_protein_chains

try:
    import prody
except ImportError:
    prody = None


_FEATURES = ("D01", "D02", "D03", "D04")
_ZERO_TOLERANCE = 1e-6  # Absolute eigenvalue threshold used by ProDy 2.6.1.


def _set_nonzero_modes(
    model, matrix: np.ndarray, expected_zeros: int, zero_mode_tolerance: float = _ZERO_TOLERANCE,
) -> bool:
    """Diagonalize the elastic network matrix and assign all nonzero modes to ProDy.

    Args:
        model: ProDy model with a Kirchhoff or Hessian matrix.
        matrix: Copy of the model's real symmetric matrix.
        expected_zeros: Expected number of zero modes (one translational mode
            for GNM or six rigid-body modes for ANM).
        zero_mode_tolerance: Eigenvalues below this threshold count as zero.

    Returns:
        True if the zero-mode count matches and at least one nonzero mode exists.
    """
    eigenvalues, eigenvectors = eigh(matrix, driver="evd", overwrite_a=True)
    first = np.searchsorted(eigenvalues, zero_mode_tolerance)
    if first != expected_zeros or first == len(eigenvalues):
        return False
    model.setEigens(eigenvectors[:, first:], eigenvalues[first:])
    return True


def _node_features(
    coords: np.ndarray, *, gnm_cutoff: float = 7.0, gnm_gamma: float = 1.0,
    anm_cutoff: float = 15.0, anm_gamma: float = 1.0, zero_mode_tolerance: float = _ZERO_TOLERANCE,
) -> np.ndarray:
    """Compute GNM and ANM features from all nonzero modes on the same wild-type Calpha nodes.

    Args:
        coords: Calpha coordinates in angstroms, with target nodes followed by partner nodes.
        gnm_cutoff: GNM contact distance cutoff in angstroms.
        gnm_gamma: GNM spring constant.
        anm_cutoff: ANM contact distance cutoff in angstroms.
        anm_gamma: ANM spring constant.
        zero_mode_tolerance: Eigenvalue threshold for both models.

    Returns:
        Matrix with one row per node and columns D01-D04. GNM must have
        one zero mode and ANM must have six. Features from a failed model
        are NaN.
    """
    n = len(coords)
    values = np.full((n, len(_FEATURES)), np.nan)
    if prody is None or n < 2 or not np.isfinite(coords).all():
        return values

    atoms = prody.AtomGroup("WT assembly")
    atoms.setCoords(coords)
    try:
        gnm = prody.GNM()
        gnm.buildKirchhoff(atoms, cutoff=gnm_cutoff, gamma=gnm_gamma, kdtree=False)
        if _set_nonzero_modes(gnm, gnm.getKirchhoff(), 1, zero_mode_tolerance):
            msf = prody.calcSqFlucts(gnm)
            if np.isfinite(msf).all() and (msf > 0).all():
                values[:, 0] = msf / msf.mean()
                # DFI divides each row sum by the total of the self-normalized
                # PRS matrix, including the diagonal.
                values[:, 1] = prody.calcDynamicFlexibilityIndex(gnm, atoms, select="all", norm=True)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass

    try:
        anm = prody.ANM()
        with np.errstate(divide="raise", invalid="raise"):
            anm.buildHessian(atoms, cutoff=anm_cutoff, gamma=anm_gamma, kdtree=False)
        if _set_nonzero_modes(anm, anm.getHessian(), 6, zero_mode_tolerance):
            prs, effectiveness, sensitivity = prody.calcPerturbResponse(anm, turbo=True)
            if (prs.diagonal() == 1).all():
                # ProDy excludes self-response from the column means
                # (sensitivity) and row means (effectiveness).
                values[:, 2] = sensitivity
                values[:, 3] = effectiveness
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass

    values[~np.isfinite(values)] = np.nan
    return values


class DynamicsEncoder:
    """Add wild-type target-chain dynamics features to mutations in input order.

    Substitutions at the same reference position share feature values. Both models
    and their normalizations use all observed Calpha atoms in the selected chains.

    Attributes:
        mutations: Mutation records that receive D01-D04 during encoding.
        pdb_path: Wild-type structure path, or None if unavailable.
        mapping: Target sequence and its author residue identifiers.
        chain_a: Author ID of the target chain.
        chain_b: Optional author ID or ordered tuple of partner IDs.
        model_options: GNM and ANM parameters used to score the selected assembly.
    """

    def __init__(
        self,
        records: MutationInput,
        pdb_path: str | Path | None,
        mapping: ChainSequence,
        *,
        chain_a: str | None = None,
        chain_b: str | tuple[str, ...] | None = None,
        gnm_cutoff: float = 7.0,
        gnm_gamma: float = 1.0,
        anm_cutoff: float = 15.0,
        anm_gamma: float = 1.0,
        zero_mode_tolerance: float = _ZERO_TOLERANCE,
    ) -> None:
        """Load mutations and specify how reference positions map to the wild-type chain.

        Args:
            records: Mapped mutation records or a file in author coordinates.
            pdb_path: Wild-type PDB or mmCIF file. Only the first model is used.
            mapping: Query sequence and its author residue identifiers.
            chain_a: Author chain ID of the target chain carrying the mutations.
            chain_b: Optional partner ID or tuple of partner IDs for the elastic network.
            gnm_cutoff: GNM contact distance cutoff in angstroms.
            gnm_gamma: GNM spring constant.
            anm_cutoff: ANM contact distance cutoff in angstroms.
            anm_gamma: ANM spring constant.
            zero_mode_tolerance: Eigenvalue threshold for both models.

        Raises:
            ValueError: If chain_a disagrees with the mapping or a mutation
                file row is malformed.
        """
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping = mapping
        if chain_a is not None and chain_a != mapping.chain_id:
            raise ValueError("The target chain must match the sequence mapping")
        self.chain_a = mapping.chain_id
        self.chain_b = chain_b if chain_b != self.chain_a else None
        self.model_options = dict(
            gnm_cutoff=gnm_cutoff, gnm_gamma=gnm_gamma, anm_cutoff=anm_cutoff,
            anm_gamma=anm_gamma, zero_mode_tolerance=zero_mode_tolerance,
        )
        self.mutations = read_mutations(records, target=mapping)

    def _site_features(self) -> dict:
        """Map assembly-wide feature values to the requested target positions.

        Returns:
            D01-D04 feature dictionaries keyed by (reference position, wild-type residue).
        """
        if self.pdb_path is None:
            return {}
        try:
            partners = (self.chain_b,) if isinstance(self.chain_b, str) else self.chain_b or ()
            chain_ids = tuple(dict.fromkeys((self.chain_a, *partners)))
            target, *partner_chains = read_protein_chains(self.pdb_path, chain_ids)
            mapped = mapped_residues(self.mapping, target)
        except (OSError, PDBException, ValueError, KeyError, StopIteration):
            return {}

        nodes = [residue for residue in target if "CA" in residue]
        node_indices = {residue.id: i for i, residue in enumerate(nodes)}
        positions = {}
        for pos, wt in {(r["position"], r["wt"]) for r in self.mutations}:
            residue = mapped.get(pos)
            if (residue is not None and residue.id in node_indices
                    and protein_letters_3to1[residue.resname] == wt
                    and self.mapping.sequence[pos - 1] == wt):
                positions[pos, wt] = node_indices[residue.id]
        if not positions:
            return {}
        nodes.extend(residue for chain in partner_chains for residue in chain if "CA" in residue)
        values = _node_features(np.array([residue["CA"].coord for residue in nodes]), **self.model_options)
        return {site: dict(zip(_FEATURES, values[i])) for site, i in positions.items()}

    def encode(self) -> None:
        """Add relative MSF, DFI, PRS sensitivity, and PRS effectiveness in place."""
        sites = self._site_features()
        missing = dict.fromkeys(_FEATURES, np.nan)
        for record in self.mutations:
            record.update(sites.get((record["position"], record["wt"]), missing))

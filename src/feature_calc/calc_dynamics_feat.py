"""Compute GNM and ANM features D01-D04 for Calpha nodes in the wild-type target chain."""

from collections.abc import Collection
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.PDBExceptions import PDBException
import numpy as np
from scipy.linalg import eigh

from src.utils.mutations import read_mutations
from src.utils.struct_chains import mapped_residues, read_chains, read_optional_reference

try:
    import prody
except ImportError:
    prody = None


_FEATURES = ("D01", "D02", "D03", "D04")
_ZERO_TOLERANCE = 1e-6  # Absolute eigenvalue threshold used by ProDy 2.6.1.


def _set_nonzero_modes(model, matrix: np.ndarray, expected_zeros: int) -> bool:
    """Diagonalize the elastic network matrix and assign all nonzero modes to ProDy.

    Args:
        model: ProDy model with a Kirchhoff or Hessian matrix.
        matrix: Copy of the model's real symmetric matrix.
        expected_zeros: Expected number of zero modes (one translational mode
            for GNM or six rigid-body modes for ANM).

    Returns:
        True if the zero-mode count matches and at least one nonzero mode exists.
    """
    eigenvalues, eigenvectors = eigh(matrix, driver="evd", overwrite_a=True)
    first = np.searchsorted(eigenvalues, _ZERO_TOLERANCE)
    if first != expected_zeros or first == len(eigenvalues):
        return False
    model.setEigens(eigenvectors[:, first:], eigenvalues[first:])
    return True


def _node_features(coords: np.ndarray) -> np.ndarray:
    """Compute GNM and ANM features from all nonzero modes on the same wild-type Calpha nodes.

    Args:
        coords: Calpha coordinates in angstroms, in target-chain residue order.

    Returns:
        Matrix with one row per node and columns D01-D04. At the ProDy 2.6.1
        threshold of 1e-6, GNM must have one zero mode and ANM must have six.
        Features from a failed model are NaN.
    """
    n = len(coords)
    values = np.full((n, len(_FEATURES)), np.nan)
    if prody is None or n < 2 or not np.isfinite(coords).all():
        return values

    atoms = prody.AtomGroup("WT A")
    atoms.setCoords(coords)
    try:
        gnm = prody.GNM()
        gnm.buildKirchhoff(atoms, cutoff=7.0, gamma=1.0, kdtree=False)
        if _set_nonzero_modes(gnm, gnm.getKirchhoff(), expected_zeros=1):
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
            anm.buildHessian(atoms, cutoff=15.0, gamma=1.0, kdtree=False)
        if _set_nonzero_modes(anm, anm.getHessian(), expected_zeros=6):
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
    """Add wild-type chain A dynamics features to mutation records in input order.

    Substitutions at the same reference position share feature values. Observed
    Calpha atoms at unrequested and low-confidence sites contribute to both models
    and to whole-chain normalization.
    """

    def __init__(
        self,
        path: str | Path,
        pdb_path: str | Path | None,
        mapping_path: str | Path | None,
        *,
        chain_a: str = "A",
        reference_fasta: str | Path | None = None,
        low_confidence_sites: Collection[int] = (),
    ) -> None:
        """Load mutations and specify how reference positions map to the wild-type chain.

        Args:
            path: Mutation file with an identifier and one substitution per line.
            pdb_path: Wild-type PDB or mmCIF file. Only the first model is used.
            mapping_path: CSV mapping reference positions to author residue
                numbers and insertion codes.
            chain_a: Author chain ID of the target chain carrying the mutations.
            reference_fasta: Optional FASTA whose first sequence is used to
                check the wild-type residue at each requested position.
            low_confidence_sites: One-based reference positions to label with NaN.
        """
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.chain_a = chain_a
        self.reference = read_optional_reference(reference_fasta)
        self.low_confidence_sites = set(low_confidence_sites)
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace the current mutation records with those in the file, in order.

        Args:
            path: Text file with an identifier and one amino acid substitution per line.
        """
        self.mutations = read_mutations(path)

    def _site_features(self) -> dict:
        """Map whole-chain feature values to the requested reference positions.

        Returns:
            D01-D04 feature dictionaries keyed by (reference position, wild-type residue).
        """
        if self.pdb_path is None or self.mapping_path is None:
            return {}
        try:
            target, _ = read_chains(self.pdb_path, self.chain_a, None)
            mapped = mapped_residues(self.mapping_path, target)
        except (OSError, PDBException, ValueError, KeyError, StopIteration):
            return {}

        nodes = [residue for residue in target if "CA" in residue]
        node_indices = {residue.id: i for i, residue in enumerate(nodes)}
        positions = {}
        for pos, wt in {(r["position"], r["wt"]) for r in self.mutations}:
            residue = mapped.get(pos)
            if (residue is not None and residue.id in node_indices
                    and pos not in self.low_confidence_sites
                    and protein_letters_3to1[residue.resname] == wt
                    and (self.reference is None or self.reference[pos - 1:pos] == wt)):
                positions[pos, wt] = node_indices[residue.id]
        if not positions:
            return {}
        values = _node_features(np.array([residue["CA"].coord for residue in nodes]))
        return {site: dict(zip(_FEATURES, values[i])) for site, i in positions.items()}

    def encode(self) -> None:
        """Add relative MSF, DFI, PRS sensitivity, and PRS effectiveness in place."""
        sites = self._site_features()
        missing = dict.fromkeys(_FEATURES, np.nan)
        for record in self.mutations:
            record.update(sites.get((record["position"], record["wt"]), missing))

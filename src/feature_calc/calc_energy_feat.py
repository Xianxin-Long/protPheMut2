"""Encode FoldX 5.1 stability (G01) and binding (G02) changes in kcal/mol."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import logging
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import get_ident

from src.utils.energy_structure import prepare_structure
from src.utils.foldx import FOLDX_RUNS, FoldX
from src.utils.mutations import MutationInput, read_mutations
from src.utils.struct_chains import ChainSequence


def _call_foldx(operation, *args, **kwargs):
    """Run a FoldX operation and log failures so other jobs can proceed.

    Args:
        operation: FoldX constructor or backend method to call.
        *args: Positional arguments passed to the operation.
        **kwargs: Keyword arguments passed to the operation.

    Returns:
        The operation's result, or None after an I/O, value, or subprocess error.
    """
    try:
        return operation(*args, **kwargs)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logging.getLogger(__name__).warning("FoldX %s failed: %s", operation.__name__, error)
        return None


class EnergyEncoder:
    """Compute G01 on the mutated chain and G02 on the declared A/B chain groups.

    Attributes:
        mutations: Mutation records that receive G01 and G02 in kcal/mol.
        group_a: Author chain IDs in group A, with the mutated chain first.
        group_b: Author chain IDs in group B, empty for a monomer.
        pdb_path: Wild-type structure path, or None if unavailable.
        residue_map: Target sequence and its author residue identifiers.
        interface_reliable: Whether to use group B for binding calculations.
        foldx_executable: Optional path to the FoldX executable.
        foldx_options: Model count and solution conditions passed to FoldX.
        num_thread: Maximum number of concurrent substitutions per branch.
        peptide_break_distance: C-N distance threshold for a break, in angstroms.
    """

    def __init__(
        self,
        path: MutationInput,
        pdb_path: str | Path | None,
        residue_map: ChainSequence,
        *,
        chain_a: str | Sequence[str] = "A",
        chain_b: str | Sequence[str] | None = None,
        interface_reliable: bool = True,
        foldx_executable: str | Path | None = None,
        number_of_runs: int = FOLDX_RUNS,
        num_thread: int = 1,
        temperature_kelvin: float = 298,
        pH: float = 7,
        ion_strength: float = 0.05,
        peptide_break_distance: float = 1.8,
    ) -> None:
        """Load mutations and configure the FoldX stability and binding calculations.

        Args:
            path: A mutation file or normalized mutation records in input order.
            pdb_path: Path to the wild-type PDB or mmCIF file, or None.
            residue_map: Author residues and query positions for the target chain.
            chain_a: Author chain ID or sequence of IDs for group A. The first
                chain carries the mutation.
            chain_b: Author chain ID or sequence of IDs for group B. Omit for
                a monomer.
            interface_reliable: Whether to compute G02 when complex input is
                available.
            foldx_executable: Path to the FoldX executable. If omitted, the
                backend locates it.
            number_of_runs: Number of paired FoldX models per substitution.
            num_thread: Maximum number of FoldX substitutions to score concurrently.
            temperature_kelvin: FoldX calculation temperature in kelvin.
            pH: Solution pH used for FoldX.
            ion_strength: Solution ionic strength in molar units.
            peptide_break_distance: C-N distance in angstroms at which a peptide break is recorded.

        Raises:
            ValueError: If a mutation file row is malformed.
        """
        self.group_a = (chain_a,) if isinstance(chain_a, str) else tuple(chain_a)
        self.group_b = (chain_b,) if isinstance(chain_b, str) else tuple(chain_b or ())
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.residue_map = residue_map
        self.interface_reliable = interface_reliable
        self.foldx_executable = foldx_executable
        self.num_thread = num_thread
        self.foldx_options = dict(number_of_runs=number_of_runs, temperature_kelvin=temperature_kelvin,
                                  pH=pH, ion_strength=ion_strength)
        self.peptide_break_distance = peptide_break_distance
        self.read_mutations(path)

    def read_mutations(self, path: MutationInput) -> None:
        """Replace mutations in file order.

        Args:
            path: A mutation file or normalized mutation records.

        Raises:
            ValueError: If a file row has invalid fields or a malformed substitution.
        """
        self.mutations = read_mutations(path, target=self.residue_map)

    def _score_branch(self, backend, folder, jobs, groups):
        """Repair the wild-type structure once and score each distinct substitution.

        Args:
            backend: Configured FoldX backend for repair and model calculations.
            folder: Branch directory containing the prepared input PDB.
            jobs: Distinct FoldX substitution strings in scoring order.
            groups: Pair of working chain groups. An empty second group
                selects stability scoring.

        Returns:
            Mean energy changes in kcal/mol keyed by substitution. The result
            omits unavailable scores and is empty if repair fails.
        """
        repaired = _call_foldx(backend.repair, folder)
        if repaired is None:
            return {}

        workers = min(self.num_thread, len(jobs))

        def score(substitution):
            """Score one substitution against the repaired wild-type structure.

            Args:
                substitution: FoldX mutation string using the working chain and
                    residue identifiers.

            Returns:
                Mean mutant-minus-wild-type energy in kcal/mol for this branch,
                or None if the model or score is unavailable.
            """
            cwd = folder / f"worker_{get_ident()}" if workers > 1 else None
            return _call_foldx(backend.model, folder / substitution, repaired, substitution,
                               groups=groups, cwd=cwd)

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                values = list(pool.map(score, jobs))
        else:
            values = map(score, jobs)
        return {sub: value for sub, value in zip(jobs, values) if value is not None}

    def encode(self) -> None:
        """Write G01 and G02 in input order using temporary FoldX inputs and results."""
        stability, binding = {}, {}
        with TemporaryDirectory(prefix="foldx-") as directory:
            folder = Path(directory)
            sites, groups = prepare_structure(self.pdb_path, self.group_a,
                                              self.group_b if self.interface_reliable else (),
                                              folder, self.residue_map, self.peptide_break_distance)
            substitutions = []
            for record in self.mutations:
                number = sites.get((record["position"], record["wt"]))
                substitutions.append(f"{record['wt']}A{number}{record['mut']}" if number is not None else None)
            jobs = dict.fromkeys(sub for sub in substitutions if sub is not None)
            if jobs:
                backend = _call_foldx(FoldX, self.foldx_executable, **self.foldx_options)
                if backend is not None:
                    stability = self._score_branch(backend, folder / "A", jobs, ("A", ""))
                    if (folder / "AB" / "input.pdb").is_file():
                        binding = self._score_branch(backend, folder / "AB", jobs, groups)

        for record, sub in zip(self.mutations, substitutions, strict=True):
            record["G01"] = stability.get(sub, math.nan)
            record["G02"] = binding.get(sub, math.nan)

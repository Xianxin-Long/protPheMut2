"""Encode FoldX 5.1 stability (G01) and binding (G02) changes in kcal/mol."""

from collections.abc import Sequence
from contextlib import nullcontext
import json
import logging
import math
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from src.utils.energy_structure import prepare_structure
from src.utils.foldx import FOLDX_RUNS, FoldX
from src.utils.mutations import MutationInput, read_mutations
from src.utils.struct_chains import ChainSequence


def _call_foldx(operation, *args, **kwargs):
    """Run a FoldX operation and let other jobs proceed if it fails.

    Args:
        operation: FoldX constructor or backend method to call.
        *args: Positional arguments for the operation.
        **kwargs: Keyword arguments for the operation.

    Returns:
        The operation's result, or None on an I/O, value, or subprocess error.
    """
    try:
        return operation(*args, **kwargs)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logging.getLogger(__name__).warning("FoldX %s failed: %s", operation.__name__, error)
        return None


def _score_branch(backend, folder, jobs, groups):
    """Score one FoldX branch and collect the models used for each mutation.

    Args:
        backend: Configured FoldX instance.
        folder: Branch directory containing the prepared wild-type structure.
        jobs: Mutation names mapped to WT identity, FoldX number, and mutant identity.
        groups: Pair of tool chain groups for the branch.

    Returns:
        Mean energy differences and the per-mutation model pair records.
    """
    scores = {}
    model_pairs = {}
    repaired = _call_foldx(backend.repair, folder)
    if repaired is None:
        return scores, model_pairs
    for mutation, (wt, number, mut) in jobs.items():
        substitution = f"{wt}A{number}{mut}"
        runs = _call_foldx(backend.model, folder / mutation, repaired, substitution,
                           binding=bool(groups[1]), groups=groups)
        model_pairs[mutation] = runs or []
        deltas = [run["delta"] for run in model_pairs[mutation] if run["delta"] is not None]
        if deltas and len(deltas) == backend.number_of_runs:
            scores[mutation] = mean(deltas)
    return scores, model_pairs


class EnergyEncoder:
    """Compute G01 on the mutated chain and G02 on the declared A/B chain groups.

    The shared residue map links the mutation file's author numbers to query
    positions and the prepared FoldX model. Omit chain_b for a monomer.
    encode() adds both features to mutations in input order. Its optional
    run directory makes the same single-chain models available to NetworkEncoder.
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
            temperature_kelvin: FoldX calculation temperature in kelvin.
            pH: Solution pH used for FoldX.
            ion_strength: Solution ionic strength in molar units.
            peptide_break_distance: C-N distance in angstroms at which a peptide break is recorded.
        """
        self.group_a = (chain_a,) if isinstance(chain_a, str) else tuple(chain_a)
        self.group_b = (chain_b,) if isinstance(chain_b, str) else tuple(chain_b or ())
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.residue_map = residue_map
        self.tool_sites: dict[tuple[int, str], int] = {}
        self.interface_reliable = interface_reliable
        self.foldx_executable = foldx_executable
        self.foldx_options = dict(number_of_runs=number_of_runs, temperature_kelvin=temperature_kelvin,
                                  pH=pH, ion_strength=ion_strength)
        self.peptide_break_distance = peptide_break_distance
        self.read_mutations(path)

    def read_mutations(self, path: MutationInput) -> None:
        """Replace mutations in file order.

        Args:
            path: A mutation file or normalized mutation records.
        """
        self.mutations = read_mutations(path, target=self.residue_map)

    def encode(self, *, run_dir: str | Path | None = None) -> None:
        """Calculate G01/G02 and optionally retain the models for network features.

        Args:
            run_dir: Empty directory owned by the caller. When supplied, it retains
                the model files and G01 pair manifest. By default
                the encoder cleans up its private temporary directory.
        """
        stability, binding = {}, {}
        workspace = TemporaryDirectory(prefix="foldx-") if run_dir is None else nullcontext(run_dir)
        with workspace as directory:
            folder = Path(directory)
            sites, groups, _ = prepare_structure(
                self.pdb_path, self.group_a, self.group_b, folder, self.residue_map,
                peptide_break_distance=self.peptide_break_distance)
            self.tool_sites = {(pos, site["wt"]): site["tool_number"] for pos, site in sites.items()}
            jobs = {}
            requested_jobs = []
            for record in self.mutations:
                pos, wt = record["position"], record["wt"]
                site = sites.get(pos)
                if site and site["complete_backbone"] and site["wt"] == wt:
                    jobs[record["mutation"]] = (wt, site["tool_number"], record["mut"])
                    requested_jobs.append(record["mutation"])
                else:
                    requested_jobs.append(None)

            backend = _call_foldx(FoldX, self.foldx_executable, **self.foldx_options) if jobs else None
            if backend is not None:
                stability, pairs = _score_branch(backend, folder / "A", jobs, ("A", ""))
                if run_dir is not None:
                    variants = {name: {"G01": {"directory": f"A/{name}", "runs": runs,
                                               "tool_number": jobs[name][1]}}
                                for name, runs in pairs.items()}
                    manifest = {"foldx": backend.metadata, "required_pairs": backend.number_of_runs,
                                "variants": variants}
                    (folder / "energy_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                if self.interface_reliable and (folder / "AB" / "input.pdb").is_file():
                    binding, _ = _score_branch(backend, folder / "AB", jobs, groups)

        for record, job in zip(self.mutations, requested_jobs, strict=True):
            record["G01"] = stability.get(job, math.nan)
            record["G02"] = binding.get(job, math.nan)

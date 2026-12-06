"""Encode FoldX 5.1 stability (G01) and binding (G02) changes in kcal/mol."""

from collections.abc import Collection, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import mkdtemp

from src.utils.energy_structure import prepare_structure
from src.utils.foldx import FoldX
from src.utils.mutations import read_mutations
from src.utils.struct_chains import read_optional_reference


_BRANCHES = {"A": "G01", "AB": "G02"}


def _summary(runs):
    """Summarize FoldX energy differences between mutants and matched wild types.

    Args:
        runs: Paired-run records. Each delta is the mutant-minus-wild-type
            energy in kcal/mol, or None for an unusable pair.

    Returns:
        A dictionary of the raw runs, valid pair count, mean, sample standard
        deviation, and range. The mean requires exactly five valid pairs, the
        standard deviation at least two, and the range at least one.
    """
    deltas = [run["delta"] for run in runs if run["delta"] is not None]
    return {
        "value": mean(deltas) if len(deltas) == 5 else None, "n_valid": len(deltas),
        "sd": stdev(deltas) if len(deltas) > 1 else None,
        "range": max(deltas) - min(deltas) if deltas else None,
        "runs": runs,
    }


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
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class EnergyEncoder:
    """Compute G01 on the mutated chain and G02 on the declared A/B chain groups.

    Use author chain IDs and a one-based reference-to-structure mapping CSV.
    The first chain of group A carries the mutation. Omit chain_b for a monomer.
    encode() adds both features to mutations in input order. run_dir contains
    the paired energies, their summary and the original FoldX files.
    """

    def __init__(
        self,
        path: str | Path,
        pdb_path: str | Path | None,
        mapping_path: str | Path | None,
        *,
        chain_a: str | Sequence[str] = "A",
        chain_b: str | Sequence[str] | None = None,
        reference_fasta: str | Path | None = None,
        low_confidence_sites: Collection[int] = (),
        interface_reliable: bool = True,
        output_dir: str | Path = "output/energy",
        foldx_executable: str | Path | None = None,
    ) -> None:
        """Load mutations and configure the FoldX stability and binding calculations.

        Args:
            path: Mutation file with an identifier and a substitution such as
                A42V on each line.
            pdb_path: Path to the wild-type PDB or mmCIF file, or None.
            mapping_path: CSV mapping one-based reference positions to author
                residue numbers and insertion codes.
            chain_a: Author chain ID or sequence of IDs for group A. The first
                chain carries the mutation.
            chain_b: Author chain ID or sequence of IDs for group B. Omit for
                a monomer.
            reference_fasta: Optional FASTA whose first sequence is used to
                check the wild-type residue at each site.
            low_confidence_sites: One-based reference positions to skip when
                computing energies.
            interface_reliable: Whether to compute G02 when complex input is
                available.
            output_dir: Parent directory for each run's FoldX files and
                energy manifest.
            foldx_executable: Path to the FoldX executable. If omitted, the
                backend locates it.
        """
        self.group_a = (chain_a,) if isinstance(chain_a, str) else tuple(chain_a)
        self.group_b = (chain_b,) if isinstance(chain_b, str) else tuple(chain_b or ())
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.reference = read_optional_reference(reference_fasta)
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.output_dir = Path(output_dir)
        self.foldx_executable = foldx_executable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace mutations in file order and clear the previous run's directory reference.

        Args:
            path: Text file with an identifier and one amino acid substitution per line.
        """
        self.mutations = read_mutations(path)
        self.run_dir = None

    def _save_manifest(self, manifest):
        """Write the energy manifest to a temporary file before replacing the old copy.

        Args:
            manifest: JSON-serializable run context and per-variant results.
        """
        path = self.run_dir / "energy_manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def _score_branch(self, backend, branch, groups, variants):
        """Repair the structure once, then score each mutant with its own matched wild type.

        Args:
            backend: FoldX backend for structure repair and mutant modeling.
            branch: A for single-chain stability (G01), or AB for binding
                between chain groups (G02).
            groups: Two groups of FoldX chain IDs. The second group is an
                empty string for a single-chain calculation.
            variants: Filtered variant records whose G01 or G02 summaries
                are updated in place.
        """
        feature = _BRANCHES[branch]
        folder = self.run_dir / branch
        repaired = _call_foldx(backend.repair, folder)
        if repaired is None:
            return
        for variant in variants:
            model_dir = folder / variant["variant_id"]
            directory = model_dir.relative_to(self.run_dir).as_posix()
            runs = _call_foldx(backend.model, model_dir, repaired, variant["substitution"],
                               binding=branch == "AB", groups=groups)
            result = _summary(runs or [])
            result["directory"] = directory
            result["build_tables"] = {
                kind: path.name for kind in ("PdbList", "Raw", "Dif", "Average")
                if (path := model_dir / f"{kind}_{repaired.stem}.fxout").is_file()
            }
            variant[feature] = result

    def encode(self) -> None:
        """Write G01/G02 in input order, with NaN wherever five pairs are unavailable."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(mkdtemp(prefix="foldx-", dir=self.output_dir)).resolve()
        sites, groups, context = prepare_structure(
            self.pdb_path, self.mapping_path, self.group_a, self.group_b, self.run_dir)

        variants = {}
        jobs = []
        for record in self.mutations:
            key, pos, wt = record["mutation"], record["position"], record["wt"]
            if key in variants:
                continue
            site = sites.get(pos)
            variant = {"variant_id": key, "ref_position": pos, "site": site,
                       "substitution": f"{wt}A{site['tool_number']}{record['mut']}" if site else None,
                       "G01": _summary([]), "G02": _summary([])}
            variants[key] = variant
            reference_matches = self.reference is None or self.reference[pos - 1:pos] == wt
            if (site and site["complete_backbone"] and site["wt"] == wt
                    and reference_matches and pos not in self.low_confidence_sites):
                jobs.append(variant)

        backend = _call_foldx(FoldX, self.foldx_executable) if jobs else None
        manifest = {
            "unit": "kcal/mol", "difference": "mutant - matched wild type",
            "required_pairs": 5, "sd_ddof": 1, "structure": context,
            "reference_sequence_sha256": sha256(self.reference.encode()).hexdigest() if self.reference else None,
            "author_chain_groups": [self.group_a, self.group_b], "tool_chain_groups": groups,
            "interface_reliable": self.interface_reliable,
            "low_confidence_sites": sorted(self.low_confidence_sites),
            "input_order": [r["mutation"] for r in self.mutations], "variants": variants,
            "foldx": backend.metadata if backend else None,
        }
        self._save_manifest(manifest)
        if backend is not None:
            self._score_branch(backend, "A", ("A", ""), jobs)
            self._save_manifest(manifest)
            if self.interface_reliable and (self.run_dir / "AB" / "input.pdb").is_file():
                self._score_branch(backend, "AB", groups, jobs)
                self._save_manifest(manifest)

        for record in self.mutations:
            variant = variants[record["mutation"]]
            for feature in _BRANCHES.values():
                value = variant[feature]["value"]
                record[feature] = value if value is not None else math.nan

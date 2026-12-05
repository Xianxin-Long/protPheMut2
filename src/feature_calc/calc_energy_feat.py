"""Encode FoldX 5.1 stability (G01) and binding (G02) changes in kcal/mol."""

from collections.abc import Collection, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
from tempfile import mkdtemp

from scripts.residue_mapping import read_fasta_1
from src.utils.energy_structure import prepare_structure
from src.utils.foldx import FoldX
from src.utils.mutations import read_mutations


_BRANCHES = {"A": "G01", "AB": "G02"}


def _summary(runs):
    """FoldX returns one delta per matched pair and None for an unusable pair."""
    deltas = [run["delta"] for run in runs if run["delta"] is not None]
    return {
        "value": mean(deltas) if len(deltas) == 5 else None, "n_valid": len(deltas),
        "sd": stdev(deltas) if len(deltas) > 1 else None,
        "range": max(deltas) - min(deltas) if deltas else None,
        "runs": runs,
    }


def _call_foldx(operation, *args, **kwargs):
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
        self.group_a = (chain_a,) if isinstance(chain_a, str) else tuple(chain_a)
        self.group_b = (chain_b,) if isinstance(chain_b, str) else tuple(chain_b or ())
        self.pdb_path = Path(pdb_path) if pdb_path is not None else None
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        self.reference = read_fasta_1(reference_fasta) if reference_fasta is not None else None
        self.low_confidence_sites = set(low_confidence_sites)
        self.interface_reliable = interface_reliable
        self.output_dir = Path(output_dir)
        self.foldx_executable = foldx_executable
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        self.mutations = read_mutations(path)
        self.run_dir = None

    def _save_manifest(self, manifest):
        path = self.run_dir / "energy_manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def _score_branch(self, backend, branch, groups, variants):
        """Repair the branch once, then build an independent paired WT for each variant."""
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
        if backend:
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

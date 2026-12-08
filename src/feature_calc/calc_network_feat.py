"""Calculate N01-N04 on NACENpy graphs of paired FoldX G01 models."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess

from Bio.Data.PDBData import protein_letters_1to3
from Bio.PDB.PDBExceptions import PDBException
import networkx as nx
import numpy as np

from src.utils.mutations import read_mutations
from src.utils.struct_chains import unique_residue_pairs

try:
    import nacen
except ImportError:
    nacen = None


_FEATURES = ("N01", "N02", "N03", "N04")
_MISSING = np.full(len(_FEATURES), np.nan)
_DSSP = Path(__file__).resolve().parents[2] / "tools/bin/mkdssp.cmd"


def _read_tool_sites(path: Path) -> dict[tuple[int, str], int]:
    """Resolve unique target-chain coordinates from an energy run's mapping table.

    Args:
        path: Residue mapping exported by the structure preparation step.

    Returns:
        Tool numbers keyed by reference position and consistent WT identity.
    """
    pairs = []
    identities = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["tool_chain"] not in ("A", "") or not row["ref_pos"]:
                continue
            try:
                pos = int(row["ref_pos"])
            except ValueError:
                continue
            try:
                number = int(row["tool_number"]) if row["tool_chain"] == "A" else None
            except (ValueError, TypeError):
                number = None
            pairs.append((pos, number))
            identities[pos].add(row["wt"])
    sites = {}
    for pos, number in unique_residue_pairs(pairs).items():
        if number is not None and len(identities[pos]) == 1:
            wt, = identities[pos]
            sites[pos, wt] = number
    return sites


def _contact_graph(path: Path, mkdssp: str | Path, residue_dis: float = 7.0,
                   energy_threshold: float = 0.0) -> nx.Graph:
    """Build NACENpy's contact and peptide edges on one G01 model.

    Args:
        path: Single-chain model PDB with tool chain ID A.
        mkdssp: DSSP executable for this model.
        residue_dis: NACENpy contact distance cutoff in angstroms.
        energy_threshold: NACENpy contact potential threshold.

    Returns:
        The native NACENpy graph, or an empty graph for an unavailable backend
        or a structure outside the independent A branch.
    """
    if nacen is None:
        return nx.Graph()
    structure = nacen.parsePDB(path)
    model = next(structure.get_models())
    if set(model.child_dict) != {"A"}:
        return nx.Graph()
    # NACENpy and DSSP use HIS for all three FoldX histidine protonation states.
    for residue in model["A"]:
        if residue.resname in {"H1S", "H2S", "H3S"}:
            residue.resname = "HIS"
    return nacen.NACEN(structure, residue_dis=residue_dis, energy_threshold=energy_threshold,
                       weight_type="none", mkdssp=str(mkdssp)).graph


def _node_metrics(graph: nx.Graph, node, max_iter: int = 10000, tol: float = 1e-13) -> np.ndarray:
    """Calculate the four unweighted target-site metrics in Table 7a.

    Args:
        graph: Native contact graph including isolates.
        node: Target residue ID in this model.
        max_iter: Maximum number of eigenvector power iterations.
        tol: Convergence tolerance for eigenvector centrality.

    Returns:
        Local clustering, normalized betweenness excluding endpoints, mean
        inverse distance and L2-normalized eigenvector centrality. The last
        value is NaN for disconnected graphs or a failed power iteration.
    """
    distances = nx.single_source_shortest_path_length(graph, node)
    n = len(graph)
    harmonic = sum(1 / d for d in distances.values() if d) / (n - 1) if n > 1 else 0.0
    eigenvector = np.nan
    if len(distances) == n:
        try:
            eigenvector = nx.eigenvector_centrality(graph, max_iter=max_iter, tol=tol, weight=None)[node]
        except nx.PowerIterationFailedConvergence:
            pass
    return np.array([nx.clustering(graph, node, weight=None),
                     nx.betweenness_centrality(graph, normalized=True, endpoints=False, weight=None)[node],
                     harmonic, eigenvector])


def _pair_delta(wt, mut, wt_node, mut_node, max_iter=10000, tol=1e-13):
    """Compare a substitution on matched models with identical residue sites.

    Args:
        wt: Wild-type NACENpy graph.
        mut: Mutant NACENpy graph.
        wt_node: Native node ID of the wild-type target.
        mut_node: Native node ID of the mutant target.
        max_iter: Maximum number of eigenvector power iterations.
        tol: Convergence tolerance for eigenvector centrality.

    Returns:
        Mutant-minus-WT metrics, with NaN for an unscorable pair or metric.
    """
    if wt_node not in wt or mut_node not in mut or set(wt) - {wt_node} != set(mut) - {mut_node}:
        return _MISSING
    before = _node_metrics(wt, wt_node, max_iter, tol)
    # Only the substituted residue changes its NACENpy node ID.
    rename = {mut_node: wt_node}
    same_edges = len(wt.edges) == len(mut.edges) and all(
        wt.has_edge(rename.get(u, u), rename.get(v, v)) for u, v in mut.edges)
    after = before if same_edges else _node_metrics(mut, mut_node, max_iter, tol)
    return after - before


class NetworkEncoder:
    """Add N01-N04 to input mutation records using the G01 single-chain models."""

    def __init__(self, path: str | Path, g01_dir: str | Path | None,
                 mapping_path: str | Path | None = None, *, mkdssp: str | Path | None = None,
                 residue_dis: float = 7.0, energy_threshold: float = 0.0,
                 eigenvector_max_iter: int = 10000, eigenvector_tol: float = 1e-13) -> None:
        """Select an existing energy run and load its requested substitutions.

        Args:
            path: Two-column mutation file in input order.
            g01_dir: Energy run directory or its A subdirectory.
            mapping_path: Residue mapping CSV, by default in the run directory.
            mkdssp: DSSP executable or launcher. Defaults to the bundled Windows
                launcher when present or mkdssp on PATH.
            residue_dis: NACENpy contact distance cutoff in angstroms.
            energy_threshold: NACENpy contact potential threshold.
            eigenvector_max_iter: Maximum number of eigenvector power iterations.
            eigenvector_tol: Convergence tolerance for eigenvector centrality.
        """
        self.g01_dir = Path(g01_dir) if g01_dir is not None else None
        if self.g01_dir is not None and self.g01_dir.name != "A":
            self.g01_dir /= "A"
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        if self.mapping_path is None and self.g01_dir is not None:
            self.mapping_path = self.g01_dir.parent / "residue_mapping.csv"
        self.mkdssp = mkdssp or (_DSSP if os.name == "nt" and _DSSP.is_file() else "mkdssp")
        self.residue_dis = residue_dis
        self.energy_threshold = energy_threshold
        self.eigenvector_max_iter = eigenvector_max_iter
        self.eigenvector_tol = eigenvector_tol
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace the input mutation records.

        Args:
            path: File containing an identifier and one substitution per line.
        """
        self.mutations = read_mutations(path)

    def _variant_features(self, record, number, variants, required_pairs):
        """Average the same-run model differences for a mapped substitution.

        Args:
            record: Mutation record with wild-type and mutant identities.
            number: Target residue number in the models.
            variants: Variant records from the energy manifest.
            required_pairs: Number of matched G01 pairs expected for the run.

        Returns:
            Four mutant-minus-WT differences in feature order, or NaN for a missing pair.
        """
        wt_node = f"A:{number}:{protein_letters_1to3.get(record['wt'])}"
        mut_node = f"A:{number}:{protein_letters_1to3.get(record['mut'])}"
        try:
            branch = variants[record["mutation"]]["G01"]
            pairs = branch["runs"]
            if len(pairs) != required_pairs or {p["run"] for p in pairs} != set(range(required_pairs)):
                return _MISSING
            folder = self.g01_dir.parent / branch["directory"]
            deltas = []
            for pair in pairs:
                # The energy backend adds these fields only after validating both
                # models. Network features can still use a pair with missing scores.
                if "wt_energy" not in pair or "mut_energy" not in pair:
                    return _MISSING
                wt = _contact_graph(folder / pair["wt"], self.mkdssp, self.residue_dis, self.energy_threshold)
                mut = _contact_graph(folder / pair["mut"], self.mkdssp, self.residue_dis, self.energy_threshold)
                deltas.append(_pair_delta(wt, mut, wt_node, mut_node,
                                          self.eigenvector_max_iter, self.eigenvector_tol))
            return np.mean(deltas, axis=0)
        except (OSError, ValueError, TypeError, KeyError, StopIteration, PDBException, subprocess.SubprocessError):
            return _MISSING

    def encode(self) -> None:
        """Write N01-N04 in place, preserving input order and missing values."""
        sites = {}
        variants = {}
        required_pairs = 0
        if self.mapping_path is not None and self.g01_dir is not None:
            try:
                manifest = json.loads((self.g01_dir.parent / "energy_manifest.json").read_text(encoding="utf-8"))
                if "foldx" in manifest or "evoef" in manifest:
                    required_pairs = manifest["required_pairs"]
                    variants = manifest["variants"]
                    if isinstance(required_pairs, int) and required_pairs > 0:
                        sites = _read_tool_sites(self.mapping_path)
            except (OSError, ValueError, KeyError, TypeError):
                pass

        scores = {}
        for record in self.mutations:
            name = record["mutation"]
            if name not in scores:
                number = sites.get((record["position"], record["wt"]))
                scores[name] = (self._variant_features(record, number, variants, required_pairs)
                                if number is not None else _MISSING)
            record.update(zip(_FEATURES, scores[name]))

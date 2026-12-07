"""Calculate N01–N04 on native NACENpy graphs of five paired G01 models."""

from collections import Counter, defaultdict
import csv
import os
from pathlib import Path, PureWindowsPath
import subprocess

from Bio.Data.PDBData import protein_letters_1to3
from Bio.PDB.PDBExceptions import PDBException
import networkx as nx
import numpy as np

from src.utils.foldx import model_pair_names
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
    """Resolve unique target-chain coordinates from a FoldX mapping table.

    Args:
        path: Residue mapping exported by the FoldX preparation step.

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


def _contact_graph(path: Path, mkdssp: str | Path) -> nx.Graph:
    """Build NACENpy's contact and peptide edges on one G01 model.

    Args:
        path: Single-chain FoldX PDB with tool chain ID A.
        mkdssp: DSSP executable for this model.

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
    for residue in model["A"]:
        if residue.resname in {"H1S", "H2S", "H3S"}:
            residue.resname = "HIS"
    return nacen.NACEN(structure, residue_dis=7.0, energy_threshold=0.0,
                       weight_type="none", mkdssp=str(mkdssp)).graph


def _node_metrics(graph: nx.Graph, node) -> np.ndarray:
    """Calculate the four unweighted target-site metrics in Table 7a.

    Args:
        graph: Native contact graph including isolates.
        node: Target residue ID in this model.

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
            eigenvector = nx.eigenvector_centrality(graph, max_iter=10000, tol=1e-13, weight=None)[node]
        except nx.PowerIterationFailedConvergence:
            pass
    return np.array([nx.clustering(graph, node, weight=None),
                     nx.betweenness_centrality(graph, normalized=True, endpoints=False, weight=None)[node],
                     harmonic, eigenvector])


def _pair_delta(wt, mut, wt_node, mut_node):
    """Compare a substitution on matched models with identical residue sites.

    Args:
        wt: Wild-type NACENpy graph.
        mut: Mutant NACENpy graph.
        wt_node: Native node ID of the wild-type target.
        mut_node: Native node ID of the mutant target.

    Returns:
        Mutant-minus-WT metrics, with NaN for an unscorable pair or metric.
    """
    if wt_node not in wt or mut_node not in mut or set(wt) - {wt_node} != set(mut) - {mut_node}:
        return _MISSING
    before = _node_metrics(wt, wt_node)
    # Only the substituted residue changes its NACENpy node ID.
    rename = {mut_node: wt_node}
    same_edges = len(wt.edges) == len(mut.edges) and all(
        wt.has_edge(rename.get(u, u), rename.get(v, v)) for u, v in mut.edges)
    after = before if same_edges else _node_metrics(mut, mut_node)
    return after - before


class NetworkEncoder:
    """Add N01–N04 to input mutation records using the FoldX A branch."""

    def __init__(self, path: str | Path, g01_dir: str | Path | None,
                 mapping_path: str | Path | None = None, *, mkdssp: str | Path | None = None) -> None:
        """Select an existing FoldX run and load its requested substitutions.

        Args:
            path: Two-column mutation file in input order.
            g01_dir: FoldX run directory or its A subdirectory.
            mapping_path: FoldX residue_mapping.csv, by default in the run directory.
            mkdssp: DSSP executable or launcher. Defaults to the bundled Windows
                launcher when present or mkdssp on PATH.
        """
        self.g01_dir = Path(g01_dir) if g01_dir is not None else None
        if self.g01_dir is not None and self.g01_dir.name != "A":
            self.g01_dir /= "A"
        self.mapping_path = Path(mapping_path) if mapping_path is not None else None
        if self.mapping_path is None and self.g01_dir is not None:
            self.mapping_path = self.g01_dir.parent / "residue_mapping.csv"
        self.mkdssp = mkdssp or (_DSSP if os.name == "nt" and _DSSP.is_file() else "mkdssp")
        self.read_mutations(path)

    def read_mutations(self, path: str | Path) -> None:
        """Replace the input mutation records.

        Args:
            path: File containing an identifier and one substitution per line.
        """
        self.mutations = read_mutations(path)

    def _variant_features(self, record, number):
        """Average five same-run differences for a mapped substitution.

        Args:
            record: Mutation record with wild-type and mutant identities.
            number: Target residue number in the FoldX models.

        Returns:
            Four means in feature order. A missing pair propagates NaN.
        """
        folder = self.g01_dir / record["mutation"]
        wt_node = f"A:{number}:{protein_letters_1to3.get(record['wt'])}"
        mut_node = f"A:{number}:{protein_letters_1to3.get(record['mut'])}"
        try:
            listing = (folder / "PdbList_input_Repair.fxout").read_text().splitlines()
            listed = Counter(PureWindowsPath(line).name for line in listing)
            deltas = []
            for run in range(5):
                wt, mut = model_pair_names("input_Repair", run)
                if listed[wt] != 1 or listed[mut] != 1:
                    return _MISSING
                deltas.append(_pair_delta(_contact_graph(folder / wt, self.mkdssp),
                                          _contact_graph(folder / mut, self.mkdssp), wt_node, mut_node))
        except (OSError, ValueError, KeyError, StopIteration, PDBException, subprocess.SubprocessError):
            return _MISSING
        return np.mean(deltas, axis=0)

    def encode(self) -> None:
        """Write N01–N04 in place, preserving input order and missing values."""
        sites = {}
        if self.mapping_path is not None and self.g01_dir is not None:
            try:
                sites = _read_tool_sites(self.mapping_path)
            except (OSError, ValueError, KeyError):
                pass

        scores = {}
        for record in self.mutations:
            name = record["mutation"]
            if name not in scores:
                number = sites.get((record["position"], record["wt"]))
                scores[name] = self._variant_features(record, number) if number is not None else _MISSING
            record.update(zip(_FEATURES, scores[name]))

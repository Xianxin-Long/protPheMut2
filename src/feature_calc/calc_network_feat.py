"""N01-N04 for virtual substitutions on the entire input WT structure."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
import logging
from multiprocessing import get_context
import os
from pathlib import Path
from subprocess import SubprocessError

from Bio.Data.PDBData import protein_letters_1to3
from Bio.PDB.PDBExceptions import PDBException
import networkx as nx
import numpy as np

from src.utils.mutations import MutationInput, read_mutations
from src.utils.network_structure import network_input
from src.utils.struct_chains import ChainSequence, read_chain_sequence

try:
    import nacen
except ImportError:
    nacen = None


_FEATURES = ("N01", "N02", "N03", "N04")
_MISSING = np.full(4, np.nan)
_DSSP = Path(__file__).resolve().parents[2] / "tools/bin/mkdssp.cmd"
_LOG = logging.getLogger(__name__)


def _global_metrics(graph, max_iter, tol):
    """Compute unweighted betweenness and eigenvector centralities for all nodes.

    Args:
        graph: Nonempty undirected residue contact graph.
        max_iter: Maximum number of eigenvector power iterations.
        tol: Convergence tolerance passed to the eigenvector solver.

    Returns:
        Two node-to-centrality mappings, in betweenness and eigenvector order.
        The eigenvector mapping is empty for disconnected graphs or if the
        solver fails to converge.
    """
    betweenness = nx.betweenness_centrality(graph, normalized=True, endpoints=False, weight=None)
    if not nx.is_connected(graph):
        return betweenness, {}
    try:
        eigen = nx.eigenvector_centrality(graph, max_iter=max_iter, tol=tol, weight=None)
    except nx.PowerIterationFailedConvergence:
        eigen = {}
    return betweenness, eigen


def _site_metrics(graph, node, global_metrics):
    """Collect the four unweighted network features for one residue.

    Args:
        graph: Residue contact graph.
        node: Residue node to evaluate in the graph.
        global_metrics: Betweenness and eigenvector mappings for this graph.

    Returns:
        An array of clustering, betweenness, normalized harmonic centrality,
        and eigenvector centrality, in N01–N04 order. An unavailable
        eigenvector value is NaN.
    """
    betweenness, eigen = global_metrics
    distances = nx.single_source_shortest_path_length(graph, node)
    harmonic = sum(1 / d for d in distances.values() if d) / (len(graph) - 1) if len(graph) > 1 else 0.
    return np.array([nx.clustering(graph, node, weight=None), betweenness[node],
                     harmonic, eigen.get(node, np.nan)])


class _Reference:
    """Hold the wild-type topology and contact candidates used across substitutions.

    Attributes:
        graph: Wild-type residue contact graph for the whole assembly.
        target_nodes: Graph nodes keyed by target-chain author number and
            insertion code.
        candidates: Geometric contact pairs indexed by endpoint. Pairs that
            always carry a backbone bond are omitted.
        max_iter: Maximum iterations for eigenvector centrality.
        tol: Convergence tolerance for eigenvector centrality.
        energy: NACEN function that scores a pair of residue attribute mappings.
    """

    def __init__(self, net, work_to_author, target, max_iter, tol):
        """Index target-chain nodes and contacts that a substitution can change.

        Args:
            net: Wild-type NACEN network with its graph and contact energies.
            work_to_author: Mapping from working (chain, residue number,
                insertion code) tuples to their author identifiers.
            target: Chain sequence identifying the mutated chain.
            max_iter: Maximum number of eigenvector power iterations.
            tol: Convergence tolerance for eigenvector centrality.
        """
        self.graph = net.graph
        self.max_iter = max_iter
        self.tol = tol
        self.energy = nacen._energy
        self.target_nodes = {}
        for node, attrs in self.graph.nodes(data=True):
            insertion = attrs["insert"].strip() if isinstance(attrs["insert"], str) else ""
            work = (attrs["chain"], attrs["resno"], insertion)
            author = work_to_author.get(work, work)
            if author[0] == target.chain_id:
                self.target_nodes[author[1:]] = node

        self.candidates = defaultdict(list)
        # contact_energy includes every pair inside the Cα cutoff, even for CE >= 0.
        for pair in net.contact_energy.itertuples(index=False):
            edge = (pair.ResidueFrom, pair.ResidueTo)
            # A peptide bond keeps this edge in the unweighted graph for every substitution.
            if self.graph.get_edge_data(*edge, default={}).get("backbone"):
                continue
            self.candidates[edge[0]].append(edge)
            self.candidates[edge[1]].append(edge)

    @cached_property
    def global_metrics(self):
        """Wild-type betweenness and eigenvector centralities keyed by graph node."""
        return _global_metrics(self.graph, self.max_iter, self.tol)

    def score_site(self, job):
        """Score all requested substitutions at a shared wild-type node.

        Args:
            job: Tuple of the node, mutant three-letter residue codes, and
                contact energy threshold.

        Returns:
            The node and a mapping from mutant code to its N01–N04 changes.
        """
        node, mutants, threshold = job
        before = _site_metrics(self.graph, node, self.global_metrics)
        return node, {mutant: self.score(node, mutant, threshold, before) for mutant in mutants}

    def score(self, node, residue, threshold, before):
        """Measure site metric changes for a virtual residue substitution.

        Args:
            node: Target node in the wild-type graph.
            residue: Three-letter code of the substituted amino acid.
            threshold: Candidate contacts with energy below this value form edges.
            before: Wild-type N01–N04 values for this node.

        Returns:
            The four site metrics after substitution minus their wild-type values.
        """
        graph = self.graph
        # IDs remain WT site keys. Only the target residue type changes for ERCE.
        substituted = {**graph.nodes[node], "resid": residue}
        added, removed = [], []
        for left, right in self.candidates[node]:
            left_attrs = substituted if left == node else graph.nodes[left]
            right_attrs = substituted if right == node else graph.nodes[right]
            # NACENpy selects the ERCE table and its orientation from both WT DSSP classes.
            favorable = self.energy(left_attrs, right_attrs) < threshold
            if favorable != graph.has_edge(left, right):
                changes = added if favorable else removed
                changes.append((left, right))

        after = before
        if added or removed:
            virtual = graph.copy()
            virtual.remove_edges_from(removed)
            virtual.add_edges_from(added)
            metrics = _global_metrics(virtual, self.max_iter, self.tol)
            after = _site_metrics(virtual, node, metrics)
        return after - before


def _init_worker(reference):
    """Store the wild-type reference for reuse by this worker process.

    Args:
        reference: Prepared reference network shared across the worker's jobs.
    """
    global _worker_reference
    _worker_reference = reference


def _score_site(job):
    """Score a site using the current worker's reference network.

    Args:
        job: Tuple of the target node, mutant residue codes, and energy threshold.

    Returns:
        The node and a mapping from mutant code to its four network changes.
    """
    return _worker_reference.score_site(job)


def _author_site(record):
    """Extract the PDB author residue ID from a mutation record.

    Args:
        record: Mutation with an explicit author number or a substitution string.

    Returns:
        The residue number and insertion code, or None if the number in the
        substitution string cannot be parsed.
    """
    if "author_number" in record:
        return record["author_number"], record.get("insertion_code", "").strip()
    token = record["mutation"][1:-1]
    insertion = token[-1] if token[-1:].isalpha() else ""
    try:
        return int(token[:-1] if insertion else token), insertion
    except ValueError:
        return None


class NetworkEncoder:
    """Score target-chain substitutions on the contact graph of the whole assembly.

    Attributes:
        mutations: Mutation records that receive the N01–N04 score changes.
        wt_structure: Wild-type structure path, or None if unavailable.
        target: Optional target sequence with its author residue identifiers.
        chain_a: Author chain ID used when reading the target sequence.
        mkdssp: DSSP executable used for secondary structure assignment.
        residue_dis: Cα distance cutoff in angstroms for candidate contacts.
        energy_threshold: Upper energy bound for a favorable contact, exclusive.
        eigenvector_max_iter: Maximum iterations for eigenvector centrality.
        eigenvector_tol: Convergence tolerance for eigenvector centrality.
        num_thread: Maximum number of worker processes for site scoring.
    """

    def __init__(self, path: MutationInput, wt_structure: str | Path | None,
                 target: ChainSequence | None = None, *, chain_a: str | None = None,
                 mkdssp: str | Path | None = None, residue_dis: float = 7.0,
                 energy_threshold: float = 0.0, eigenvector_max_iter: int = 10000,
                 eigenvector_tol: float = 1e-13, num_thread: int = 1) -> None:
        """Configure the assembly, target chain, and virtual substitution scores.

        Args:
            path: Two-column mutation file or iterable of parsed records.
            wt_structure: Wild-type PDB or mmCIF file for the complete assembly.
            target: Optional target-chain sequence and author residue mapping.
            chain_a: Author chain ID used to read the sequence if target is
                omitted. Defaults to A in that case.
            mkdssp: Optional path or command for the DSSP executable.
            residue_dis: Cα distance cutoff in angstroms for candidate contacts.
            energy_threshold: Candidate pairs form contacts below this energy.
            eigenvector_max_iter: Maximum number of eigenvector iterations.
            eigenvector_tol: Convergence tolerance for eigenvector centrality.
            num_thread: Maximum number of site-scoring worker processes.

        Raises:
            ValueError: If num_thread is less than one or a mutation file row
                is malformed.
        """
        self.wt_structure = Path(wt_structure) if wt_structure is not None else None
        self.target = target
        self.chain_a = chain_a if chain_a is not None else (target.chain_id if target else "A")
        self.mkdssp = mkdssp or (_DSSP if os.name == "nt" and _DSSP.is_file() else "mkdssp")
        self.residue_dis = residue_dis
        self.energy_threshold = energy_threshold
        self.eigenvector_max_iter = eigenvector_max_iter
        self.eigenvector_tol = eigenvector_tol
        if num_thread < 1:
            raise ValueError("num_thread must be a positive integer")
        self.num_thread = num_thread
        self.read_mutations(path)

    def read_mutations(self, path: MutationInput) -> None:
        """Replace the encoder's mutation records in input order.

        Args:
            path: Two-column mutation file or an iterable of parsed records.

        Raises:
            ValueError: A file row has invalid fields or a malformed substitution.
        """
        self.mutations = read_mutations(path, target=self.target)

    def _target_site(self, record, sequence):
        """Resolve a mutation to the target chain's author residue ID.

        Args:
            record: Mutation record with its wild-type letter and site.
            sequence: Target chain sequence and author residue mapping.

        Returns:
            The author residue number and insertion code, or None for an
            unresolved site, a wild-type mismatch, or conflicting coordinates.
        """
        author = _author_site(record)
        pos = record.get("position")
        if self.target is None:
            pos = sequence.query_position(*author) if author is not None else None
        if pos is None or not 1 <= pos <= len(sequence.sequence) or sequence.sequence[pos - 1] != record["wt"]:
            return None
        mapped = sequence.residue_ids[pos - 1]
        if "author_number" in record and mapped != author:
            return None
        return mapped

    def _prepare_network(self):
        """Build the wild-type contact network for the input assembly.

        Returns:
            The target sequence, NACEN network, and indexed reference. On a
            handled preparation error, sets N01–N04 to NaN for every mutation
            and returns None.
        """
        try:
            target = self.target or read_chain_sequence(self.wt_structure, self.chain_a)
            coordinates, work_to_author = network_input(self.wt_structure)
            net = nacen.NACEN(coordinates, residue_dis=self.residue_dis, energy_threshold=self.energy_threshold,
                              weight_type="none", mkdssp=str(self.mkdssp))
            reference = _Reference(net, work_to_author, target, self.eigenvector_max_iter, self.eigenvector_tol)
        except (OSError, ValueError, TypeError, ImportError, KeyError, StopIteration, PDBException, SubprocessError) as exc:
            _LOG.warning("WT network unavailable: %s", exc)
            for record in self.mutations:
                record.update(zip(_FEATURES, _MISSING))
            return None
        return target, net, reference

    def _group_sites(self, target, net, reference):
        """Group mutations by network node and mutant residue for scoring.

        Args:
            target: Chain sequence used to locate each mutation.
            net: Wild-type NACEN network used to check residue identity.
            reference: Index mapping target-chain author sites to graph nodes.

        Returns:
            A nested mapping from node and three-letter mutant code to matching
            records. Records that cannot be scored receive NaN for N01–N04.
        """
        sites = defaultdict(dict)
        for record in self.mutations:
            site = self._target_site(record, target)
            node = reference.target_nodes.get(site)
            wt = protein_letters_1to3.get(record["wt"])
            mutant = protein_letters_1to3.get(record["mut"])
            if node is not None and mutant is not None and net.graph.nodes[node]["resid"] == wt:
                sites[node].setdefault(mutant, []).append(record)
            else:
                record.update(zip(_FEATURES, _MISSING))

        return sites

    def _parallel_scores(self, reference, jobs, workers):
        """Distribute site-scoring jobs across worker processes.

        Args:
            reference: Wild-type network reference used by each worker.
            jobs: Site jobs containing a node, mutant codes, and energy threshold.
            workers: Maximum number of worker processes.

        Returns:
            A list of (node, scores by mutant code) pairs in job order.
        """
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_init_worker, initargs=(reference,)) as pool:
            futures = [pool.submit(_score_site, job) for job in jobs]
            return [future.result() for future in futures]

    def encode(self) -> None:
        """Write the four mutant-minus-WT scores into each mutation record in input order."""
        prepared = self._prepare_network()
        if prepared is None:
            return
        target, net, reference = prepared
        sites = self._group_sites(target, net, reference)
        jobs = [(node, tuple(mutants), self.energy_threshold) for node, mutants in sites.items()]
        workers = min(self.num_thread, len(jobs))
        if workers > 1:
            # Compute WT centralities once before sharing them with all workers.
            _ = reference.global_metrics
            scores = self._parallel_scores(reference, jobs, workers)
        else:
            scores = [reference.score_site(job) for job in jobs]
        for node, mutant_scores in scores:
            for mutant, values in mutant_scores.items():
                for record in sites[node][mutant]:
                    record.update(zip(_FEATURES, values))

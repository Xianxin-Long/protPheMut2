"""Parses alignments and encodes mutation-level evolutionary features.

A3M complex alignments use ColabFold chain-length metadata. Residues use alphabetical
amino-acid order, with separate codes for gaps and unknown residues.
Mutation positions are one-based, while alignment slices are zero-based.
"""

import dataclasses
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from src.utils import direct_coupling_analysis as dca
from src.utils import entropy, iqtree
from src.utils.mutations import MutationInput, read_mutations


_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_RESIDUE_CODES = {residue: code for code, residue in enumerate(_AMINO_ACIDS + "-")}
MSASource = Literal["independent", "unpaired", "paired", "unverified"]


def _remove_a3m_insertions(sequence: str) -> str:
    """Remove lowercase insertions and dots from an A3M sequence.

    Args:
        sequence: Sequence text from one A3M record.

    Returns:
        The remaining alignment characters in input order, including gap hyphens.
    """
    return "".join(
        character
        for character in sequence
        if not (character.islower() or character == ".")
    )


@dataclasses.dataclass
class EncodedMSA:
    """An encoded multiple sequence alignment and its chain boundaries.

    Attributes:
        encoded_msa: Array of shape (n_sequences, n_positions) with uint8
            residue codes. Standard amino acids use codes 0 through 19 in
            alphabetical order, gaps use 20, and unknown residues use 21.
        chain_slices: Zero-based, half-open (start, end) column boundaries
            for each chain, in alignment order.
        reference_positions: Optional one-based full-reference positions for
            each input column, with zero for query gaps. Without a map, each
            chain is numbered from its first ungapped query residue.
        source: Search provenance declared by the producer. Independent is a
            dedicated single-chain search and unpaired is the ColabFold export
            of independent searches. Undeclared inputs remain unverified.
        source_chain_index: Original index of the first chain in this alignment.
            Zero identifies the target A, including a directly supplied A MSA.
        aligned_query: Original query letters, including gaps. These preserve
            the identity of ambiguous residues that share integer code 21.
        headers: Original row identifiers in alignment order.
    """

    encoded_msa: np.ndarray
    chain_slices: tuple[tuple[int, int], ...]
    reference_positions: np.ndarray | None = None
    source: MSASource = "unverified"
    source_chain_index: int = 0
    aligned_query: str | None = None
    headers: tuple[str, ...] | None = None

    def filter_by_coverage(self) -> "EncodedMSA | None":
        """Keep rows with standard amino acids in at least 50% of all columns.

        Coverage spans the entire row, including both chains in a paired MSA.

        Returns:
            The filtered rows and headers with all original columns, or None
            if the reference row is missing or fails the coverage threshold.
        """
        keep = (self.encoded_msa < 20).mean(axis=1) >= 0.5
        if not keep.size or not keep[0]:
            return None
        positions = dca.reference_map(self.encoded_msa[0], self.chain_slices[0][1], self.reference_positions)
        return dataclasses.replace(
            self, encoded_msa=self.encoded_msa[keep], reference_positions=positions,
            headers=tuple(self.headers[i] for i in np.flatnonzero(keep)) if self.headers is not None else None,
        )

    def has_independent_a(self) -> bool:
        """Check the original search and chain identity for single-chain features.

        Returns:
            True for an independently searched A alignment covering one chain.
        """
        return (self.source in ("independent", "unpaired")
                and self.source_chain_index == 0 and self.has_chain_layout(1))

    def has_chain_layout(self, n_chains: int) -> bool:
        """Check whether the requested number of chains spans the alignment.

        Args:
            n_chains: Required chain count, one for intra-chain features or
                two for cross-chain features.

        Returns:
            True if that many nonempty slices cover every column exactly once
            in chain order.
        """
        if len(self.chain_slices) != n_chains:
            return False
        end = 0
        for bounds in self.chain_slices:
            if len(bounds) != 2 or bounds[0] != end or bounds[1] <= end:
                return False
            end = bounds[1]
        return end == self.encoded_msa.shape[1]


class MSAEncoder:
    """Preprocesses aligned sequences and encodes their residues as integers.

    Attributes:
        records: (header, aligned sequence) pairs in input order, with A3M
            insertions removed.
        chain_slices: Zero-based, half-open (start, end) column boundaries.
        source: Original search or export category.
        source_chain_index: Original index of the first remaining chain.
    """

    def __init__(
        self,
        records: list[tuple[str, str]],
        chain_slices: list[tuple[int, int]],
        *,
        source: MSASource = "unverified",
    ) -> None:
        """Stores sequence records and their chain boundaries for preprocessing.

        Args:
            records: Headers and their equal-length aligned sequences.
            chain_slices: Zero-based, half-open boundaries for each chain.
            source: Search provenance of these records before chain selection.
        """
        self.records = records
        self.chain_slices = chain_slices
        self.source = "unverified" if source == "independent" and len(chain_slices) != 1 else source
        self.source_chain_index = 0

    @classmethod
    def from_a3m(cls, path: str | Path, *, source: MSASource = "unverified") -> "MSAEncoder":
        """Read A3M records and derive chain boundaries from ColabFold metadata.

        Without metadata, an independent or unpaired search uses the aligned
        query width as a single chain.

        Args:
            path: A3M alignment file with the query in its first record.
            source: Search or export category declared by the caller.

        Returns:
            An encoder with insertions removed and chain slices in alignment
            column order.

        Raises:
            ValueError: If chain metadata is malformed or is absent for a
                paired or unverified alignment.
        """
        records = []
        header = None
        sequence_parts = []
        chain_lengths = None
        with open(path) as alignment_file:
            for line in alignment_file:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    lengths, counts = line[1:].split()
                    chain_lengths = [int(length) for length in lengths.split(",")]
                    if source == "independent" and counts != "1":
                        source = "unverified"
                elif line.startswith(">"):
                    if header is not None:
                        records.append((header, "".join(sequence_parts)))
                    header = line[1:]
                    sequence_parts = []
                else:
                    sequence_parts.append(_remove_a3m_insertions(line))
        records.append((header or "", "".join(sequence_parts)))

        if chain_lengths is None:
            if source not in ("independent", "unpaired"):
                raise ValueError("A3M chain boundaries require ColabFold chain-length metadata")
            chain_lengths = [len(records[0][1])]
        chain_slices = []
        start = 0
        for length in chain_lengths:
            end = start + length
            chain_slices.append((start, end))
            start = end
        return cls(records, chain_slices, source=source)

    def _unpaired_chain_rows(self, chain_index: int, start: int, end: int) -> list[tuple[str, str]]:
        """Find independent homologs and exactly one reference row for a chain.

        Args:
            chain_index: Selected chain in the original multichain export.
            start: First column of the selected chain.
            end: First column after the selected chain.

        Returns:
            Records in search order, with the chain query first. An empty
            list indicates missing independent rows or a conflicting query.
        """
        rows = [
            (header, seq) for i, (header, seq) in enumerate(self.records)
            if i > 0 and seq[start:end].strip("-")
            and not seq[:start].strip("-") and not seq[end:].strip("-")
        ]
        if not rows:
            return []
        query_header, query_sequence = self.records[0]
        chain_ids = query_header.split()
        if len(chain_ids) == len(self.chain_slices):
            for i, (header, sequence) in enumerate(rows):
                if header == chain_ids[chain_index]:
                    if sequence[start:end] != query_sequence[start:end]:
                        return []
                    # The ColabFold per-chain query replaces its concatenated copy.
                    # A homolog with the same sequence and another ID stays in the MSA.
                    rows.insert(0, rows.pop(i))
                    return rows
        return [self.records[0], *rows]

    def select_chain(self, chain_index: int) -> None:
        """Keep one chain while preserving its original identity and search.

        In a multichain unpaired export, keep the query and homolog rows
        padded with gaps on all other chains. A combined query alone does
        not establish that the selected chain has independent search rows.

        Args:
            chain_index: Index into chain_slices, using Python list indexing.

        Raises:
            IndexError: If chain_index is outside the available chain slices.
        """
        start, end = self.chain_slices[chain_index]
        rows = self.records
        if self.source == "unpaired" and len(self.chain_slices) > 1:
            rows = self._unpaired_chain_rows(chain_index, start, end)
        self.source_chain_index += range(len(self.chain_slices))[chain_index]
        self.records = [(header, sequence[start:end]) for header, sequence in rows]
        self.chain_slices = [(0, end - start)]

    def encode_msa(self, *, reference_positions: np.ndarray | None = None) -> EncodedMSA:
        """Returns a new encoding of the current, preprocessed alignment.

        Args:
            reference_positions: Full-reference column map for a cropped or
                discontinuous construct, in the current alignment order.

        Returns:
            An EncodedMSA with uint8 residue codes and the current chain
            boundaries. Standard amino acids use codes 0 through 19 in
            alphabetical order, gaps use 20, and unknown residues use 21.

        Raises:
            ValueError: If the aligned sequences differ in length or their
                width disagrees with the total width of the chain slices.
        """
        rows = [[_RESIDUE_CODES.get(aa, 21) for aa in seq] for _, seq in self.records]
        width = sum(end - start for start, end in self.chain_slices)
        return EncodedMSA(
            encoded_msa=np.array(rows, dtype=np.uint8).reshape(len(rows), width),
            chain_slices=tuple(self.chain_slices),
            reference_positions=reference_positions,
            source=self.source,
            source_chain_index=self.source_chain_index,
            aligned_query=self.records[0][1] if self.records else None,
            headers=tuple(header for header, _ in self.records),
        )


@dataclasses.dataclass(frozen=True)
class PairedConstruct:
    """Register the two complete query sequences used for E04.

    Attributes:
        reference_a: Expected ungapped target query, in analysis order.
        reference_b: Expected ungapped partner query, in analysis order.
        a_positions: Full coordinates of reference_a, if not numbered from one.
        b_positions: Full coordinates of reference_b, if supplied explicitly.
            By default each chain is numbered from one.
    """

    reference_a: str
    reference_b: str
    _: dataclasses.KW_ONLY
    a_positions: Sequence[int] | None = None
    b_positions: Sequence[int] | None = None

    def prepare(self, msa: EncodedMSA) -> EncodedMSA | None:
        """Check both queries and map every supplied column to reference coordinates.

        Args:
            msa: Paired alignment with both chain blocks and the query first.

        Returns:
            The full input alignment with registered coordinates. A mismatched
            query or supplied column map gives None.
        """
        if not msa.has_chain_layout(2) or not len(msa.encoded_msa):
            return None
        sites_a = (np.arange(1, len(self.reference_a) + 1) if self.a_positions is None
                   else np.asarray(self.a_positions))
        sites_b = (np.arange(1, len(self.reference_b) + 1) if self.b_positions is None
                   else np.asarray(self.b_positions))
        for sites, sequence in ((sites_a, self.reference_a), (sites_b, self.reference_b)):
            if (sites.shape != (len(sequence),) or not sites.size
                    or not np.issubdtype(sites.dtype, np.integer)
                    or sites[0] < 1 or np.any(sites[1:] <= sites[:-1])):
                return None

        boundary = msa.chain_slices[0][1]
        query = msa.encoded_msa[0]
        letters = msa.aligned_query
        if letters is None:
            if np.any(query >= 21):
                return None
            letters = "".join((_AMINO_ACIDS + "-")[code] for code in query)
        elif not np.array_equal([_RESIDUE_CODES.get(aa, 21) for aa in letters], query):
            return None
        if letters[:boundary].replace("-", "") != self.reference_a:
            return None
        if letters[boundary:].replace("-", "") != self.reference_b:
            return None
        positions = np.zeros(len(query), dtype=int)
        positions[:boundary][query[:boundary] != 20] = sites_a
        positions[boundary:][query[boundary:] != 20] = sites_b
        if msa.reference_positions is not None and not np.array_equal(msa.reference_positions, positions):
            return None

        return dataclasses.replace(msa, reference_positions=positions, aligned_query=letters)


def _mutation_columns(msa: EncodedMSA, positions: np.ndarray) -> dict[tuple[int, str], int]:
    """Map mutation sites in the full reference to chain A alignment columns.

    Args:
        msa: Encoded alignment with the query in the first row and chain A
            in the leading columns.
        positions: Full-reference positions in original alignment-column order.

    Returns:
        Zero-based column indices keyed by (full-reference position, query
        residue) for columns where the query contains a standard amino acid.
    """
    if not len(msa.encoded_msa):
        return {}
    query_a = msa.encoded_msa[0, :msa.chain_slices[0][1]]
    return {
        (position, _AMINO_ACIDS[code]): column
        for column, (position, code) in enumerate(zip(positions, query_a))
        if code < 20
    }


class EvolEncoder:
    """Calculate E01-E05 from the target and paired alignments.

    Attributes:
        mutations: Mutation records that receive E01-E05 in input order.
        msa: Filtered independent target alignment for E01, E02, E03 and E05.
        is_complex: Whether the paired E04 calculation is enabled.
        paired_msa: Filtered target-partner alignment for E04, if available.
        paired_construct: Registered full query sequences and their coordinates.
        num_thread: Number of threads per IQ-TREE or plmc fit.
        dca_settings: Parameters for intrachain and cross-chain DCA fits.
    """

    def __init__(
        self,
        path: MutationInput,
        msa: EncodedMSA | None,
        is_complex: bool,
        *,
        paired_msa: EncodedMSA | None = None,
        paired_construct: PairedConstruct | None = None,
        num_thread: int = 1,
        dca_settings: dca.DCASettings = dca.DCASettings(),
        alpha: float = 1.0,
    ) -> None:
        """Load mutations and filter both alignments by row coverage.

        Args:
            path: Two-column mutation file or parsed mutation records.
            msa: Independent chain A alignment for E01, E02, E03 and E05. For a
                multichain unpaired export, select chain zero before encoding.
                A declared paired alignment here supplies only the E04 branch.
            is_complex: Enable the E04 branch for a complex.
            paired_msa: A|B alignment for E04, in its own reference coordinates.
            paired_construct: Registered reference queries for both chains.
                Without a construct, E04 will be missing.
            num_thread: Number of threads per IQ-TREE or plmc fit.
            dca_settings: Fit and quality settings for the two independent models.
            alpha: Legacy keyword accepted for callers using the former frequency score.

        Raises:
            ValueError: If both msa and paired_msa supply a paired alignment
                or a mutation file row is malformed.
        """
        self.read_mutations(path)
        if msa is not None and msa.source == "paired" and msa.has_chain_layout(2):
            if paired_msa is not None:
                raise ValueError("Pass the independent A alignment as msa and A|B as paired_msa")
            paired_msa, msa = msa, None
        self.msa = msa.filter_by_coverage() if msa is not None and msa.has_independent_a() else msa
        self.is_complex = is_complex
        self.paired_construct = paired_construct
        self.paired_msa = None
        if (is_complex and paired_msa is not None
                and paired_msa.source == "paired" and paired_construct is not None):
            paired = paired_construct.prepare(paired_msa)
            if paired is not None:
                self.paired_msa = paired.filter_by_coverage()
        self.num_thread = num_thread
        self.dca_settings = dca_settings

    @classmethod
    def from_a3m(
        cls,
        path: MutationInput,
        target_a3m: str | Path,
        paired_a3m: str | Path | None = None,
        *,
        target_source: Literal["independent", "unpaired"] = "unpaired",
        expected_target_sequence: str | None = None,
        reference_positions: Sequence[int] | None = None,
        paired_construct: PairedConstruct | None = None,
        num_thread: int = 1,
        dca_settings: dca.DCASettings = dca.DCASettings(),
        alpha: float = 1.0,
    ) -> "EvolEncoder":
        """Prepare the independent and paired alignments for feature calculation.

        Args:
            path: Two-column mutation file or parsed records in query coordinates.
            target_a3m: Target-chain search or ColabFold unpaired alignment.
            paired_a3m: Optional ColabFold paired alignment of target and partner.
            target_source: Search provenance for the target alignment.
            expected_target_sequence: PDB-derived target sequence. If given,
                alignments must carry this query in its one-based sequence coordinates.
            reference_positions: Optional full-reference position for each target
                column, using zero for query gaps.
            paired_construct: Expected full query sequences and their coordinates.
            num_thread: Number of threads per IQ-TREE or plmc fit.
            dca_settings: Sequence weighting, fit, and quality parameters.
            alpha: Legacy keyword accepted for callers using the former frequency score.

        Returns:
            An encoder ready for encode() with both alignments in input order.

        Raises:
            ValueError: If a mutation row or alignment is malformed, or a
                supplied target query or coordinate map disagrees with the
                expected target sequence.
        """
        target = MSAEncoder.from_a3m(target_a3m, source=target_source)
        # Chain selection may discard all rows if an unpaired search has no
        # independent hits. The original target query is still verifiable.
        start, stop = target.chain_slices[0]
        target_query = target.records[0][1][start:stop]
        if target_source == "unpaired" and len(target.chain_slices) > 1:
            target.select_chain(0)
        positions = None if reference_positions is None else np.asarray(reference_positions)
        if expected_target_sequence is not None:
            if len(target.chain_slices) != 1 or target_query.replace("-", "") != expected_target_sequence:
                raise ValueError("Target A3M query does not match the PDB target sequence")
            if positions is not None:
                occupied = np.array([aa != "-" for aa in target_query])
                query_positions = np.where(occupied, occupied.cumsum(), 0)
                if not np.issubdtype(positions.dtype, np.integer) or not np.array_equal(positions, query_positions):
                    raise ValueError("Target reference_positions disagree with the PDB query coordinates")
            if paired_construct is not None and paired_construct.a_positions is not None:
                query_positions = np.arange(1, len(expected_target_sequence) + 1)
                if not np.array_equal(paired_construct.a_positions, query_positions):
                    raise ValueError("Paired a_positions disagree with the PDB query coordinates")
        paired = None
        if paired_a3m is not None:
            alignment = MSAEncoder.from_a3m(paired_a3m, source="paired")
            if expected_target_sequence is not None:
                start, stop = alignment.chain_slices[0]
                if alignment.records[0][1][start:stop].replace("-", "") != expected_target_sequence:
                    raise ValueError("Paired A3M target query does not match the PDB target sequence")
            paired = alignment.encode_msa()
        return cls(
            path, target.encode_msa(reference_positions=positions), paired is not None,
            paired_msa=paired, paired_construct=paired_construct,
            num_thread=num_thread, dca_settings=dca_settings, alpha=alpha,
        )

    def read_mutations(self, path: MutationInput) -> None:
        """Replace the mutation records used for evolutionary scoring.

        Args:
            path: Two-column mutation file or parsed records in query coordinates.

        Raises:
            ValueError: If a file row has invalid fields or a malformed substitution.
        """
        self.mutations = read_mutations(path)

    def _intra_scores(self) -> dict[tuple[int, str], tuple[float, np.ndarray | None, float]]:
        """Compute entropy, Potts log ratios and intrachain DCA with shared weights.

        Returns:
            Entropy (E01), a vector of log ratios in amino acid order (E02)
            and coupling (E03) for each (reference position, query residue).
            A failed Potts fit leaves the entropy available.
        """
        msa = self.msa
        if msa is None or not msa.has_independent_a() or not len(msa.encoded_msa):
            return {}
        weights = entropy.calculate_sequence_weights(msa.encoded_msa, self.dca_settings.identity_threshold)
        entropies, _ = entropy.calculate_site_entropy(msa.encoded_msa, weights=weights)
        intra = dca.calculate_intra_chain_dca(
            msa.encoded_msa, reference_positions=msa.reference_positions, settings=self.dca_settings,
            num_thread=self.num_thread, weights=weights,
        )
        columns = _mutation_columns(msa, intra.reference_positions)
        ratios = intra.substitution_scores
        return {
            site: (float(entropies[col]), ratios[col] if ratios is not None else None, intra.scores[col])
            for site, col in columns.items()
        }

    def _rate_scores(self) -> dict[tuple[int, str], float]:
        """Estimate target-chain site rates (E05) with IQ-TREE.

        Returns:
            Rates keyed by (reference position, query residue), with NaN for
            unscored columns. Returns an empty mapping if the independent
            target alignment has no mappable sites or is unavailable.
        """
        msa = self.msa
        if msa is None or not msa.has_independent_a() or not len(msa.encoded_msa):
            return {}
        a = msa.encoded_msa
        positions = dca.reference_map(a[0], a.shape[1], msa.reference_positions)
        columns = _mutation_columns(msa, positions)
        if not columns:
            return {}
        scores = iqtree.calculate_site_rates(a, num_threads=self.num_thread)
        return {site: float(scores[col]) for site, col in columns.items()}

    def _cross_scores(self) -> dict[tuple[int, str], float]:
        """Compute target-to-partner coupling scores (E04) from the paired alignment.

        Returns:
            Coupling scores keyed by (target reference position, query residue).
            Returns an empty mapping if the paired input or its construct is
            unavailable or cannot be matched.
        """
        paired = self.paired_msa
        if paired is None or not paired.has_chain_layout(2):
            return {}
        cross = dca.calculate_cross_chain_dca(
            paired.encoded_msa, paired.chain_slices[0][1],
            reference_positions=paired.reference_positions, settings=self.dca_settings,
            num_thread=self.num_thread,
        )
        columns = _mutation_columns(paired, cross.reference_positions)
        return {site: cross.scores[col] for site, col in columns.items()}

    def encode(self) -> None:
        """Score the paired alignment concurrently with the target-chain calculations."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            cross_task = pool.submit(self._cross_scores)
            rates = self._rate_scores()
            intra_scores = self._intra_scores()
            cross_scores = cross_task.result()

        for record in self.mutations:
            site = record["position"], record["wt"]
            record["E01"], ratios, coupling = intra_scores.get(site, (np.nan, None, np.nan))
            code = _RESIDUE_CODES.get(record.get("mut"), 20)
            record["E02"] = float(ratios[code]) if ratios is not None and code < 20 else np.nan
            record["E03"] = coupling
            record["E04"] = cross_scores.get(site, np.nan)
            record["E05"] = rates.get(site, np.nan)

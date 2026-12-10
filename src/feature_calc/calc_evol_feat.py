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
from src.utils import iqtree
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

    def filter_msa_by_coverage(self, min_coverage: float = 0.5) -> None:
        """Keeps sequences meeting the residue coverage threshold in each chain.

        Only the 20 standard amino acids count toward coverage. Each chain
        slice must have positive length. Headers retain their sequence order.
        If the reference row fails, the filtered alignment is empty.

        Args:
            min_coverage: Minimum fraction of standard amino acids per chain.
        """
        kept_records = []
        for index, (header, sequence) in enumerate(self.records):
            coverages = (
                sum(aa in _AMINO_ACIDS for aa in sequence[start:end]) / (end - start)
                if end > start else np.nan
                for start, end in self.chain_slices
            )
            if all(coverage >= min_coverage for coverage in coverages):
                kept_records.append((header, sequence))
            elif index == 0:
                break

        self.records = kept_records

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
    """Register both query sequences and the partner interval used for E04.

    Attributes:
        reference_a: Expected ungapped target query, in analysis order.
        reference_b: Full partner reference or its registered construct sequence.
        b_start: First full-reference residue of the partner construct (inclusive).
        b_end: Last full-reference residue of the partner construct (inclusive).
        a_positions: Full coordinates of reference_a, if not numbered from one.
        b_positions: Full coordinates of reference_b, if supplied explicitly.
            A reference exactly spanning the construct starts at b_start.
            Otherwise the full partner reference starts at one.
    """

    reference_a: str
    reference_b: str
    b_start: int
    b_end: int
    a_positions: Sequence[int] | None = None
    b_positions: Sequence[int] | None = None

    def prepare(self, msa: EncodedMSA) -> EncodedMSA | None:
        """Check both queries and crop B before row selection, weighting and fitting.

        Args:
            msa: Paired alignment with both chain blocks and the query first.
                B may contain the registered reference or the exact construct.

        Returns:
            An alignment with all original rows, all A columns and the registered
            B columns in full-reference coordinates. A mismatched query, range
            or supplied column map gives None.
        """
        if not msa.has_chain_layout(2) or not len(msa.encoded_msa):
            return None
        origin_b = self.b_start if len(self.reference_b) == self.b_end - self.b_start + 1 else 1
        sites_a = (np.arange(1, len(self.reference_a) + 1) if self.a_positions is None
                   else np.asarray(self.a_positions))
        sites_b = (np.arange(origin_b, origin_b + len(self.reference_b)) if self.b_positions is None
                   else np.asarray(self.b_positions))
        for sites, sequence in ((sites_a, self.reference_a), (sites_b, self.reference_b)):
            if (sites.shape != (len(sequence),) or not sites.size
                    or not np.issubdtype(sites.dtype, np.integer)
                    or sites[0] < 1 or np.any(sites[1:] <= sites[:-1])):
                return None
        first, stop = np.searchsorted(sites_b, [self.b_start, self.b_end + 1])
        if first >= stop or sites_b[first] != self.b_start or sites_b[stop - 1] != self.b_end:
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
        query_b = letters[boundary:].replace("-", "")
        if query_b != self.reference_b:
            if query_b != self.reference_b[first:stop]:
                return None
            sites_b = sites_b[first:stop]
        positions = np.zeros(len(query), dtype=int)
        positions[:boundary][query[:boundary] != 20] = sites_a
        positions[boundary:][query[boundary:] != 20] = sites_b
        if msa.reference_positions is not None and not np.array_equal(msa.reference_positions, positions):
            return None

        # Preserve query-gap columns inside the construct, but keep flanking
        # residues out of both sequence weighting and the fitted model.
        b_map = positions[boundary:]
        left = int(np.flatnonzero(b_map == self.b_start)[0]) + boundary
        right = int(np.flatnonzero(b_map == self.b_end)[0]) + boundary + 1
        columns = np.r_[0:boundary, left:right]
        return dataclasses.replace(
            msa, encoded_msa=msa.encoded_msa[:, columns],
            chain_slices=((0, boundary), (boundary, len(columns))),
            reference_positions=positions[columns],
            aligned_query=letters[:boundary] + letters[left:right],
        )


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
    """Calculate E01-E04 from the target and paired alignments.

    Attributes:
        mutations: Mutation records that receive E01-E04 in input order.
        msa: Independent target alignment used for E01-E03, if available.
        is_complex: Whether the paired E04 calculation is enabled.
        paired_msa: Target-partner alignment for E04, if available.
        paired_construct: Registered query sequences and partner interval.
        verified_pairs: Inclusion mask in paired alignment row order, if supplied.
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
        verified_pairs: np.ndarray | None = None,
        num_thread: int = 1,
        dca_settings: dca.DCASettings = dca.DCASettings(),
        alpha: float = 1.0,
    ) -> None:
        """Loads mutation records and stores their alignment context.

        Args:
            path: Two-column mutation file or parsed mutation records.
            msa: Independently searched chain A alignment for E01-E03. For a
                multichain unpaired export, select chain zero before encoding.
                A declared paired alignment here supplies only the E04 branch.
            is_complex: Enable the E04 branch for a complex.
            paired_msa: A|B alignment for E04, in its own reference coordinates.
            paired_construct: Registered reference queries and full partner interval.
                Omit when no construct is available; E04 will be missing.
            verified_pairs: Boolean mask selecting input pairs, including the query.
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
        self.msa = msa
        self.is_complex = is_complex
        self.paired_msa = paired_msa
        self.paired_construct = paired_construct
        self.verified_pairs = verified_pairs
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
        msa_min_coverage: float = 0.5,
        reference_positions: Sequence[int] | None = None,
        paired_construct: PairedConstruct | None = None,
        verified_pairs: Sequence[bool] | None = None,
        use_all_paired_rows: bool = False,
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
            msa_min_coverage: Minimum standard-residue fraction for target rows.
            reference_positions: Optional full-reference position for each target
                column, using zero for query gaps.
            paired_construct: Expected query sequences and partner interval.
            verified_pairs: Upstream verification mask in original paired A3M
                row order, including the query.
            use_all_paired_rows: Accept the pairing supplied by the A3M producer
                for every row when no explicit mask is provided.
            num_thread: Number of threads per IQ-TREE or plmc fit.
            dca_settings: Sequence weighting, fit, and quality parameters.
            alpha: Legacy keyword. Potts substitution scores use the DCA settings.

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
        target.filter_msa_by_coverage(msa_min_coverage)
        paired = None
        if paired_a3m is not None:
            alignment = MSAEncoder.from_a3m(paired_a3m, source="paired")
            if expected_target_sequence is not None:
                start, stop = alignment.chain_slices[0]
                if alignment.records[0][1][start:stop].replace("-", "") != expected_target_sequence:
                    raise ValueError("Paired A3M target query does not match the PDB target sequence")
            paired = alignment.encode_msa()
            if use_all_paired_rows and verified_pairs is None:
                verified_pairs = np.ones(len(alignment.records), dtype=bool)
        return cls(
            path, target.encode_msa(reference_positions=positions), paired is not None,
            paired_msa=paired, paired_construct=paired_construct,
            verified_pairs=None if verified_pairs is None else np.asarray(verified_pairs),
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

    def _intra_scores(self) -> tuple[dca.DCAResult | None, dict[tuple[int, str], int]]:
        """Compute the target chain's intrachain coupling and substitution scores.

        Returns:
            The DCA result and a mapping from (reference position, query
            residue) to zero-based alignment column. Without an independent
            target alignment, returns None and an empty mapping.
        """
        msa = self.msa
        if msa is None or not msa.has_independent_a():
            return None, {}
        intra = dca.calculate_intra_chain_dca(
            msa.encoded_msa, reference_positions=msa.reference_positions, settings=self.dca_settings,
            num_thread=self.num_thread,
        )
        return intra, _mutation_columns(msa, intra.reference_positions)

    def _rate_scores(self) -> dict[tuple[int, str], float]:
        """Estimate target-chain site rates with IQ-TREE.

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
        """Compute target-to-partner coupling scores from the paired alignment.

        Returns:
            Coupling scores keyed by (target reference position, query residue).
            Returns an empty mapping if the paired input or its construct is
            unavailable or cannot be matched.
        """
        if (not self.is_complex or self.paired_msa is None
                or self.paired_msa.source != "paired" or self.paired_construct is None):
            return {}
        paired = self.paired_construct.prepare(self.paired_msa)
        if paired is None:
            return {}
        cross = dca.calculate_cross_chain_dca(
            paired.encoded_msa, paired.chain_slices[0][1], verified_pairs=self.verified_pairs,
            reference_positions=paired.reference_positions, settings=self.dca_settings,
            num_thread=self.num_thread,
        )
        columns = _mutation_columns(paired, cross.reference_positions)
        return {site: cross.scores[col] for site, col in columns.items()}

    def encode(self) -> None:
        """Compute E01 before the shared E02/E03 fit. Paired E04 can run concurrently."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            rate_task = pool.submit(self._rate_scores)
            cross_task = pool.submit(self._cross_scores)
            rates = rate_task.result()
            intra, a_columns = pool.submit(self._intra_scores).result()
            cross_scores = cross_task.result()

        for record in self.mutations:
            site = record["position"], record["wt"]
            col = a_columns.get(site)
            code = _RESIDUE_CODES.get(record["mut"], 20)
            record["E01"] = rates.get(site, np.nan)
            record["E02"] = (float(intra.substitution_scores[col, code])
                             if col is not None and intra.substitution_scores is not None and code < 20 else np.nan)
            record["E03"] = intra.scores[col] if col is not None else np.nan
            record["E04"] = cross_scores.get(site, np.nan)

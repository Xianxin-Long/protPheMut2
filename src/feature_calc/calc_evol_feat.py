"""Parses alignments and encodes mutation-level evolutionary features.

A3M alignments use ColabFold chain-length metadata. Residues use alphabetical
amino-acid order, with separate codes for gaps and unknown residues.
Mutation positions are one-based, while alignment slices are zero-based.
"""

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from Bio import SeqIO
import numpy as np
from src.utils import direct_coupling_analysis as dca
from src.utils import entropy, log_likelihood_ratio
from src.utils.mutations import read_mutations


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
    """

    encoded_msa: np.ndarray
    chain_slices: tuple[tuple[int, int], ...]
    reference_positions: np.ndarray | None = None
    source: MSASource = "unverified"
    source_chain_index: int = 0
    aligned_query: str | None = None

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


class MSAParser:
    """Reads a ColabFold A3M alignment and identifies its chain boundaries.

    Attributes:
        chain_lengths: Chain lengths from the A3M metadata, or None before
            metadata is read. Valid input must contain this metadata.
        headers: Sequence headers without their leading greater-than signs.
        aligned_sequences: Sequences with lowercase insertions and dots removed.
        chain_slices: Zero-based, half-open (start, end) column boundaries.
        source: Provenance of the current file as declared by its search job.
    """

    def __init__(self, path: str, *, source: MSASource = "unverified") -> None:
        """Loads an alignment and calculates its chain boundaries.

        Args:
            path: Path to an A3M file containing chain-length metadata.
            source: Search or export category, independent of the filename.
        """
        self.read_a3m(path, source=source)
        self.calc_chain_slices()

    def read_a3m(self, path: str, *, source: MSASource = "unverified") -> None:
        """Replaces sequence records and chain lengths with data from an A3M.

        Chain metadata must have the form ``#lengths counts``, where lengths
        is a comma-separated list of integers. Call calc_chain_slices() after
        reloading to update the stored chain boundaries.

        Args:
            path: Path to an A3M file with FASTA-style sequence headers.
            source: Search or export category for this file. Reloading a parser
                requires a fresh declaration for the new alignment.

        Raises:
            OSError: If the alignment file cannot be read.
            ValueError: If chain metadata cannot be parsed.
        """
        with open(path) as alignment_file:
            lines = list(alignment_file)

        self.chain_lengths = None
        self.source = source
        current_header = None
        sequence_parts = []
        records = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                chain_lengths, counts = line[1:].split()
                self.chain_lengths = [
                    int(length) for length in chain_lengths.split(",")
                ]
                if source == "independent" and counts != "1":
                    self.source = "unverified"
                continue
            if line.startswith(">"):
                if current_header is not None:
                    records.append((current_header, "".join(sequence_parts)))
                current_header = line[1:]
                sequence_parts = []
            else:
                sequence_parts.append(line)
        records.append((current_header, "".join(sequence_parts)))

        self.headers = [header for header, _ in records]
        self.aligned_sequences = [
            _remove_a3m_insertions(sequence) for _, sequence in records
        ]

    def calc_chain_slices(self) -> None:
        """Replaces chain slices using the chain lengths read from metadata."""
        self.chain_slices = []
        start = 0
        for length in self.chain_lengths:
            end = start + length
            self.chain_slices.append((start, end))
            start = end


class MSAEncoder:
    """Preprocesses aligned sequences and encodes their residues as integers.

    Attributes:
        headers: Sequence headers in the same order as aligned_sequences.
        aligned_sequences: Aligned sequences with A3M insertions removed.
        chain_slices: Zero-based, half-open (start, end) column boundaries.
        source: Original search or export category.
        source_chain_index: Original index of the first remaining chain.
    """

    def __init__(
        self,
        headers: list[str],
        aligned_sequences: list[str],
        chain_slices: list[tuple[int, int]],
        *,
        source: MSASource = "unverified",
    ) -> None:
        """Stores sequence records and their chain boundaries for preprocessing.

        Args:
            headers: One header for each aligned sequence.
            aligned_sequences: Equal-length sequences in header order.
            chain_slices: Zero-based, half-open boundaries for each chain.
            source: Search provenance of these records before chain selection.
        """
        self.headers = headers
        self.aligned_sequences = aligned_sequences
        self.chain_slices = chain_slices
        self.source = "unverified" if source == "independent" and len(chain_slices) != 1 else source
        self.source_chain_index = 0

    @classmethod
    def from_parser(cls, parser: MSAParser) -> "MSAEncoder":
        """Create a preprocessor carrying the provenance of a parsed alignment.

        Args:
            parser: Parsed A3M with chain boundaries and a search category.

        Returns:
            A preprocessor for the complete alignment.
        """
        return cls(parser.headers, parser.aligned_sequences, parser.chain_slices,
                   source=parser.source)

    def _unpaired_chain_rows(self, chain_index: int, start: int, end: int) -> list[int]:
        """Find independent homologs and exactly one reference row for a chain.

        Args:
            chain_index: Selected chain in the original multichain export.
            start: First column of the selected chain.
            end: First column after the selected chain.

        Returns:
            Row indices in search order, with the chain query first. An empty
            list indicates missing independent rows or a conflicting query.
        """
        rows = [
            i for i, seq in enumerate(self.aligned_sequences)
            if i > 0 and seq[start:end].strip("-")
            and not seq[:start].strip("-") and not seq[end:].strip("-")
        ]
        if not rows:
            return []
        chain_ids = self.headers[0].split()
        if len(chain_ids) == len(self.chain_slices):
            for i in rows:
                if self.headers[i] == chain_ids[chain_index]:
                    if self.aligned_sequences[i][start:end] != self.aligned_sequences[0][start:end]:
                        return []
                    # The ColabFold per-chain query replaces its concatenated copy.
                    # A homolog with the same sequence and another ID stays in the MSA.
                    rows.remove(i)
                    rows.insert(0, i)
                    return rows
        return [0, *rows]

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
        if self.source == "unpaired" and len(self.chain_slices) > 1:
            rows = self._unpaired_chain_rows(chain_index, start, end)
            self.headers = [self.headers[i] for i in rows]
            self.aligned_sequences = [self.aligned_sequences[i] for i in rows]
        self.source_chain_index += range(len(self.chain_slices))[chain_index]
        self.aligned_sequences = [
            sequence[start:end] for sequence in self.aligned_sequences
        ]
        self.chain_slices = [(0, end - start)]

    def deduplicate_msa(self) -> None:
        """Keeps the first occurrence and header of each distinct sequence."""
        seen = set()
        unique_headers = []
        unique_sequences = []

        for header, sequence in zip(self.headers, self.aligned_sequences):
            if sequence in seen:
                continue
            seen.add(sequence)
            unique_headers.append(header)
            unique_sequences.append(sequence)

        self.headers = unique_headers
        self.aligned_sequences = unique_sequences

    def filter_msa_by_coverage(self, min_coverage: float = 0.5) -> None:
        """Keeps sequences meeting the residue coverage threshold in each chain.

        Only the 20 standard amino acids count toward coverage. Each chain
        slice must have positive length. Headers retain their sequence order.
        If the reference row fails, the filtered alignment is empty.

        Args:
            min_coverage: Minimum fraction of standard amino acids per chain.
        """
        kept_headers = []
        kept_sequences = []
        for index, (header, sequence) in enumerate(zip(self.headers, self.aligned_sequences)):
            coverages = (
                sum(aa in _AMINO_ACIDS for aa in sequence[start:end]) / (end - start)
                if end > start else np.nan
                for start, end in self.chain_slices
            )
            if all(coverage >= min_coverage for coverage in coverages):
                kept_headers.append(header)
                kept_sequences.append(sequence)
            elif index == 0:
                break

        self.headers = kept_headers
        self.aligned_sequences = kept_sequences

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
            ValueError: If the aligned sequences have different lengths.
        """
        rows = [[_RESIDUE_CODES.get(aa, 21) for aa in seq] for seq in self.aligned_sequences]
        width = sum(end - start for start, end in self.chain_slices)
        return EncodedMSA(
            encoded_msa=np.array(rows, dtype=np.uint8).reshape(len(rows), width),
            chain_slices=tuple(self.chain_slices),
            reference_positions=reference_positions,
            source=self.source,
            source_chain_index=self.source_chain_index,
            aligned_query=self.aligned_sequences[0] if self.aligned_sequences else None,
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

    @classmethod
    def from_case(cls, case: str, reference_fasta: str | Path) -> "PairedConstruct | None":
        """Load the registered partner range and the two case reference sequences.

        Args:
            case: Study complex, either 7MYN or MEK1_BRAF.
            reference_fasta: Case FASTA with target A followed by partner B.

        Returns:
            The E04 construct defined for this complex in the research plan,
            or None if the case or its two reference sequences are unavailable.
        """
        try:
            start, end = {"7MYN": (323, 598), "MEK1_BRAF": (432, 726)}[case]
            with open(reference_fasta, encoding="utf-8") as handle:
                reference_a, reference_b = (str(record.seq) for record in SeqIO.parse(handle, "fasta"))
        except (KeyError, OSError, ValueError):
            return None
        return cls(reference_a, reference_b, start, end)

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


def _mutation_columns(msa: EncodedMSA, model: dca.DCAResult) -> dict[tuple[int, str], int]:
    """Map mutation sites in the full reference to chain A alignment columns.

    Args:
        msa: Encoded alignment with the query in the first row and chain A
            in the leading columns.
        model: DCA result containing the width and reference positions of chain A.

    Returns:
        Zero-based column indices keyed by (full-reference position, query
        residue) for columns where the query contains a standard amino acid.
    """
    if not len(msa.encoded_msa):
        return {}
    query_a = msa.encoded_msa[0, :model.chain_length_a]
    return {
        (position, _AMINO_ACIDS[code]): column
        for column, (position, code) in enumerate(zip(model.reference_positions, query_a))
        if code < 20
    }


class EvolEncoder:
    """Adds E01-E04 to mutation records and retains both DCA results for QC."""

    def __init__(
        self,
        path: str,
        msa: EncodedMSA | None,
        is_complex: bool,
        *,
        paired_msa: EncodedMSA | None = None,
        paired_construct: PairedConstruct | None = None,
        verified_pairs: np.ndarray | None = None,
        dca_settings: dca.DCASettings = dca.DCASettings(),
    ) -> None:
        """Loads mutation records and stores their alignment context.

        Args:
            path: Path to the mutation file, with two whitespace-separated
                fields per line. The second field uses notation such as A42V.
            msa: Independently searched chain A alignment for E01-E03. For a
                multichain unpaired export, select chain zero before encoding.
                A declared paired alignment here supplies only the E04 branch.
            is_complex: Enable the E04 branch for a complex.
            paired_msa: A|B alignment for E04, in its own reference coordinates.
            paired_construct: Registered reference queries and full partner interval.
                Omit when no construct is available; E04 will be missing.
            verified_pairs: Boolean mask in paired_msa row order, including the
                query. True identifies a row verified upstream for both chains.
            dca_settings: Fit and quality settings for the two independent models.

        Raises:
            ValueError: If both msa and paired_msa supply a paired alignment.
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
        self.dca_settings = dca_settings
        self.intra_dca: dca.DCAResult | None = None
        self.cross_dca: dca.DCAResult | None = None

    def read_mutations(self, path: str) -> None:
        """Replaces mutation records with entries read from a text file.

        Args:
            path: Path to a file with an identifier and a mutation such as
                A42V on each line. Residue positions are one-based.

        Raises:
            OSError: If the mutation file cannot be read.
            ValueError: If a line does not have two fields or its mutation
                position cannot be parsed as an integer.
        """
        self.mutations = read_mutations(path)

    def encode(self) -> None:
        """Write A entropy, substitution log ratio, intra-A DCA and A|B DCA.

        Each model is fitted once per alignment. A mutation is looked up by
        its one-based reference position and WT residue in each query. Missing
        alignments, unmapped sites and failed DCA scores give NaN.
        """
        a_columns = {}
        self.intra_dca = None
        if self.msa is not None and self.msa.has_independent_a():
            a = self.msa.encoded_msa
            self.intra_dca = dca.calculate_intra_chain_dca(
                a,
                reference_positions=self.msa.reference_positions,
                settings=self.dca_settings,
            )
            a_columns = _mutation_columns(self.msa, self.intra_dca)
            if a_columns:
                # Reuse the A weights when DCA kept all rows. E01/E02 retain
                # their original weighting if DCA collapsed duplicate rows.
                weights = self.intra_dca.weights
                if len(weights) != len(a):
                    weights = None
                site_entropies, counts = entropy.calculate_site_entropy(a, weights=weights)

        cross_scores = {}
        self.cross_dca = None
        paired = None
        if (self.is_complex and self.paired_msa is not None
                and self.paired_msa.source == "paired" and self.paired_construct is not None):
            paired = self.paired_construct.prepare(self.paired_msa)
        if paired is not None:
            self.cross_dca = dca.calculate_cross_chain_dca(
                paired.encoded_msa, paired.chain_slices[0][1],
                verified_pairs=self.verified_pairs,
                reference_positions=paired.reference_positions,
                settings=self.dca_settings,
            )
            cross_scores = {
                site: self.cross_dca.scores[col]
                for site, col in _mutation_columns(paired, self.cross_dca).items()
            }

        for record in self.mutations:
            site = (record["position"], record["wt"])
            col = a_columns.get(site)
            if col is None:
                record["E01"] = record["E02"] = record["E03"] = np.nan
            else:
                record["E01"] = float(site_entropies[col])
                record["E02"] = log_likelihood_ratio.calculate_substitution_score(
                    counts, col + 1, record["wt"], record["mut"],
                )
                record["E03"] = self.intra_dca.scores[col]
            record["E04"] = cross_scores.get(site, np.nan)

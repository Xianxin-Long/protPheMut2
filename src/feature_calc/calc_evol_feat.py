"""Parses alignments and encodes mutation-level evolutionary features.

A3M alignments use ColabFold chain-length metadata. Residues use alphabetical
amino-acid order, with separate codes for gaps and unknown residues.
Mutation positions are one-based, while alignment slices are zero-based.
"""

import dataclasses
import numpy as np
from src.utils import direct_coupling_analysis as dca
from src.utils import entropy, log_likelihood_ratio
from src.utils.mutations import read_mutations


_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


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
    """

    encoded_msa: np.ndarray
    chain_slices: tuple[tuple[int, int], ...]
    reference_positions: np.ndarray | None = None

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
    """

    def __init__(self, path: str) -> None:
        """Loads an alignment and calculates its chain boundaries.

        Args:
            path: Path to an A3M file containing chain-length metadata.
        """
        self.read_a3m(path)
        self.calc_chain_slices()

    def read_a3m(self, path: str) -> None:
        """Replaces sequence records and chain lengths with data from an A3M.

        Chain metadata must have the form ``#lengths counts``, where lengths
        is a comma-separated list of integers. Call calc_chain_slices() after
        reloading to update the stored chain boundaries.

        Args:
            path: Path to an A3M file with FASTA-style sequence headers.

        Raises:
            OSError: If the alignment file cannot be read.
            ValueError: If chain metadata cannot be parsed.
        """
        with open(path) as alignment_file:
            lines = list(alignment_file)

        self.chain_lengths = None
        current_header = None
        sequence_parts = []
        records = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                chain_lengths, _ = line[1:].split()
                self.chain_lengths = [
                    int(length) for length in chain_lengths.split(",")
                ]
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
    """

    def __init__(
        self,
        headers: list[str],
        aligned_sequences: list[str],
        chain_slices: list[tuple[int, int]],
    ) -> None:
        """Stores sequence records and their chain boundaries for preprocessing.

        Args:
            headers: One header for each aligned sequence.
            aligned_sequences: Equal-length sequences in header order.
            chain_slices: Zero-based, half-open boundaries for each chain.
        """
        self.headers = headers
        self.aligned_sequences = aligned_sequences
        self.chain_slices = chain_slices

    def select_chain(self, chain_index: int) -> None:
        """Keeps one chain and resets its column boundaries to start at zero.

        Args:
            chain_index: Index into chain_slices, using Python list indexing.

        Raises:
            IndexError: If chain_index is outside the available chain slices.
        """
        start, end = self.chain_slices[chain_index]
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
        residue_to_code = {
            residue: index for index, residue in enumerate(_AMINO_ACIDS)
        }
        residue_to_code["-"] = 20
        rows = [[residue_to_code.get(aa, 21) for aa in seq] for seq in self.aligned_sequences]
        width = sum(end - start for start, end in self.chain_slices)
        return EncodedMSA(
            encoded_msa=np.array(rows, dtype=np.uint8).reshape(len(rows), width),
            chain_slices=tuple(self.chain_slices),
            reference_positions=reference_positions,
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
        verified_pairs: np.ndarray | None = None,
        dca_settings: dca.DCASettings = dca.DCASettings(),
    ) -> None:
        """Loads mutation records and stores their alignment context.

        Args:
            path: Path to the mutation file, with two whitespace-separated
                fields per line. The second field uses notation such as A42V.
            msa: Independently searched chain A alignment for E01-E03.
                A two-chain alignment supplied here by an existing caller is
                treated as paired-only input, with E01-E03 missing.
            is_complex: Enable the E04 branch for a complex.
            paired_msa: A|B alignment for E04, in its own reference coordinates.
            verified_pairs: Boolean mask in paired_msa row order, including the
                query. True identifies a row verified upstream for both chains.
            dca_settings: Fit and quality settings for the two independent models.

        Raises:
            ValueError: If both msa and paired_msa supply a paired alignment.
        """
        self.read_mutations(path)
        if msa is not None and msa.has_chain_layout(2):
            if paired_msa is not None:
                raise ValueError("Pass the independent A alignment as msa and A|B as paired_msa")
            paired_msa, msa = msa, None
        self.msa = msa
        self.is_complex = is_complex
        self.paired_msa = paired_msa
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
        if self.msa is not None and self.msa.has_chain_layout(1):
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
        paired = self.paired_msa
        if self.is_complex and paired is not None and paired.has_chain_layout(2):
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

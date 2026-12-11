"""Select observed protein heavy atoms and map reference sites to chain residues."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import isqrt
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
import numpy as np


ResidueID = tuple[int, str]


@dataclass(frozen=True)
class ChainSequence:
    """A chain's query sequence and its mapping to author residue IDs.

    Attributes:
        chain_id: Author chain identifier in the input structure.
        sequence: Query sequence in one-letter amino acid codes.
        residue_ids: One (author number, insertion code) pair per query
            position, or None for a position without a unique mapping.
        observed_only: Whether the sequence was assembled from coordinates
            alone because a declared polymer sequence was unavailable.
    """

    chain_id: str
    sequence: str
    residue_ids: tuple[ResidueID | None, ...]
    observed_only: bool = False

    def __post_init__(self):
        """Validate the sequence map and mark repeated author IDs as unmapped.

        Raises:
            ValueError: The number of residue IDs differs from the sequence length.
        """
        if len(self.sequence) != len(self.residue_ids):
            raise ValueError("Each query position requires one residue mapping entry")
        counts = Counter(self.residue_ids)
        if any(key is not None and count > 1 for key, count in counts.items()):
            object.__setattr__(self, "residue_ids", tuple(
                key if counts[key] == 1 else None for key in self.residue_ids
            ))

    @cached_property
    def _query_positions(self) -> dict[ResidueID, int]:
        """One-based query indices keyed by uniquely assigned author residue ID."""
        return {key: pos for pos, key in enumerate(self.residue_ids, 1) if key is not None}

    def query_position(self, number: int, insertion_code: str = "") -> int | None:
        """Look up a query position by its author residue ID.

        Args:
            number: Author residue number.
            insertion_code: Author insertion code, or an empty string when absent.

        Returns:
            The one-based query index, or None if the ID has no unique mapping.
        """
        return self._query_positions.get((number, insertion_code.strip()))

    def sequence_distances(self) -> tuple[int, ...]:
        """Calculate sequence coordinates for filtering intrachain contact neighbors.

        Returns:
            A tuple of sequence coordinates starting at one. Coordinate-only
            chains preserve forward author-number gaps and count inserted
            residues separately. Declared sequences use consecutive positions.
        """
        if not self.observed_only:
            return tuple(range(1, len(self.sequence) + 1))
        distances = [1]
        for before, after in zip(self.residue_ids, self.residue_ids[1:]):
            # Keep forward author-number gaps in coordinate-only structures,
            # and count inserted residues as distinct sequence neighbours.
            step = max(1, after[0] - before[0]) if before and after else 1
            distances.append(distances[-1] + step)
        return tuple(distances)


def _first_model(path: Path) -> Model:
    """Read the first coordinate model from a structure file.

    Args:
        path: Path to a PDB or mmCIF file.

    Returns:
        The first model in file order.

    Raises:
        StopIteration: The parsed structure contains no models.
    """
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    return next(parser.get_structure("wt", path).get_models())


def _sequence_residues(chain: Chain):
    """Iterate over amino acids in the coordinate records in file order.

    Args:
        chain: Structure chain containing the observed residues.

    Yields:
        An (author residue ID, one-letter code) pair for each amino acid.
        Standard ATOM records named UNK use the code X.
    """
    for residue in chain:
        if residue.is_disordered() == 2:
            selected = min(_conformers(residue), key=lambda item: item[0], default=None)
            if selected is not None:
                residue = selected[1]
        letter = protein_letters_3to1_extended.get(residue.resname)
        if letter is None and residue.id[0] == " " and residue.resname == "UNK":
            letter = "X"
        if letter is not None and residue.id[0] != "W":
            yield (residue.id[1], residue.id[2].strip()), letter


def protein_chain_ids(path: str | Path) -> tuple[str, ...]:
    """Identify chains with amino acid coordinates in the first model.

    Args:
        path: Path to a PDB or mmCIF structure.

    Returns:
        A tuple of author chain IDs in model order.
    """
    model = _first_model(Path(path))
    return tuple(chain.id for chain in model if next(_sequence_residues(chain), None) is not None)


def _map_pdb_segments(sequence: str, entries: list[tuple[ResidueID, str]]) -> tuple:
    """Locate contiguous runs of known author sites in the declared sequence.

    Earliest and latest ordered placements agree exactly when a run has a unique
    start. Repeats with multiple valid placements therefore stay unmapped.

    Args:
        sequence: Declared one-letter chain sequence.
        entries: Ordered pairs of author residue IDs and one-letter codes.

    Returns:
        One author residue ID per unambiguous sequence position, with None
        elsewhere. If whole runs cannot be placed, the mapping uses matches
        shared by every longest common subsequence.
    """
    blocks = []
    for index, (key, letter) in enumerate(entries):
        if index:
            (previous, previous_code), _ = entries[index - 1]
            number, code = key
            adjacent = (number == previous + 1 and not code) or (
                number == previous and code and ord(code) == ord(previous_code or "@") + 1
            )
        if not index or not adjacent:
            blocks.append([])
        blocks[-1].append((key, letter))
    ids = _place_runs(sequence, blocks)
    if ids is not None:
        return ids
    return _unambiguous_matches(sequence, entries)


def _place_runs(sequence, blocks):
    """Find runs with a unique ordered placement in the declared sequence.

    Args:
        sequence: Declared one-letter chain sequence.
        blocks: Ordered runs of (author residue ID, one-letter code) pairs.

    Returns:
        A tuple indexed by sequence position with author IDs for uniquely
        placed runs and None elsewhere. Returns None if the runs cannot all
        be placed in order.
    """
    fragments = ["".join(letter for _, letter in block) for block in blocks]
    left, right = [], []
    start, end = 0, len(sequence)
    for fragment in fragments:
        offset = sequence.find(fragment, start)
        if offset < 0:
            return None
        left.append(offset)
        start = offset + len(fragment)
    for fragment in reversed(fragments):
        end = sequence.rfind(fragment, 0, end)
        right.append(end)
    ids = [None] * len(sequence)
    for block, first, last in zip(blocks, left, reversed(right)):
        if first == last:
            for pos, (key, _) in enumerate(block, first):
                ids[pos] = key
    return tuple(ids)


def _unambiguous_matches(sequence, entries):
    """Keep residue pairs shared by every longest common subsequence.

    An exact pair can be the kth match of an optimal alignment if its best
    prefix and suffix together give the optimal total. When only one pair
    can occupy rank k, every optimal alignment agrees on its coordinates.

    Args:
        sequence: Declared one-letter chain sequence.
        entries: Ordered pairs of author residue IDs and one-letter codes.

    Returns:
        A tuple indexed by sequence position with an author residue ID for
        each unambiguous match and None for every other position.
    """
    def extend(lengths, equal):
        """Update one row of longest-common-subsequence lengths in place.

        Args:
            lengths: Best lengths for sequence prefixes before this residue,
                including the empty prefix.
            equal: Boolean mask of sequence letters matching the new residue,
                in the traversal order of lengths.
        """
        candidates = np.maximum(lengths[1:], lengths[:-1] + equal)
        np.maximum.accumulate(candidates, out=lengths[1:])

    # Store only a checkpoint per block. Reconstructing its prefix rows for
    # the backward pass needs O(query length * sqrt(observed length)) space.
    letters = np.array(list(sequence))
    block_size = max(1, isqrt(len(entries)))
    forward = np.zeros(len(letters) + 1, dtype=np.int32)
    checkpoints = []
    for start in range(0, len(entries), block_size):
        checkpoints.append((start, forward.copy()))
        for _, aa in entries[start:start + block_size]:
            extend(forward, letters == aa)

    length = forward[-1]
    counts = np.zeros(length, dtype=int)
    source = np.zeros(length, dtype=int)
    destination = np.zeros(length, dtype=int)
    suffix = np.zeros_like(forward)
    for start, forward in reversed(checkpoints):
        prefixes = []
        for _, aa in entries[start:start + block_size]:
            prefixes.append(forward.copy())
            extend(forward, letters == aa)
        for offset in reversed(range(len(prefixes))):
            i = start + offset
            equal = letters == entries[i][1]
            before = prefixes[offset][:-1]
            columns = np.flatnonzero(equal & (before + 1 + suffix[1:] == length))
            ranks = before[columns]
            np.add.at(counts, ranks, 1)
            source[ranks] = i
            destination[ranks] = columns
            extend(suffix[::-1], equal[::-1])

    ids = [None] * len(sequence)
    for rank in np.flatnonzero(counts == 1):
        ids[destination[rank]] = entries[source[rank]][0]
    return tuple(ids)


def _pdb_chain_sequence(path, chain_id, serial, observed):
    """Map PDB author residue IDs onto the declared chain sequence.

    Args:
        path: Path to the PDB file containing the chain.
        chain_id: Author chain ID.
        serial: Model serial number used to select missing-residue records.
        observed: Ordered pairs of author residue IDs and one-letter codes
            from the model's coordinates.

    Returns:
        The chain sequence and its residue mapping, using only observed
        residues when the chain has no SEQRES records.
    """
    declared, missing = [], {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("SEQRES") and line[11:12] == chain_id:
                declared.extend(protein_letters_3to1_extended.get(aa, "X") for aa in line[19:70].split())
            elif line.startswith("REMARK 465") and line[19:20] == chain_id:
                model = line[11:14].strip()
                number = line[21:26].strip()
                if (not model or model == str(serial)) and number.lstrip("-").isdigit():
                    key = int(number), line[26:27].strip()
                    missing[key] = protein_letters_3to1_extended.get(line[15:18], "X")
    if not declared:
        return _observed_sequence(chain_id, observed)
    ordered = observed
    if missing and all(a[0] < b[0] for a, b in zip(observed, observed[1:])):
        # REMARK 465 identifies absent residues explicitly by author number.
        # Merge in author order only when coordinate order follows that scheme.
        ordered = sorted((missing | dict(observed)).items())
    sequence = "".join(declared)
    return ChainSequence(chain_id, sequence, _map_pdb_segments(sequence, ordered))


def _cif_chain_sequence(path, chain_id, observed):
    """Map mmCIF polymer sequence positions to author residue IDs.

    Args:
        path: Path to the mmCIF file containing the polymer and atom records.
        chain_id: Author chain ID.
        observed: Ordered pairs of author residue IDs and one-letter codes
            from the first model's coordinates.

    Returns:
        The chain sequence with unresolved or ambiguous positions unmapped.
        Falls back to the observed residues when no polymer sequence is available.
    """
    cif = MMCIF2Dict(path)
    prefix = "_pdbx_poly_seq_scheme."
    slots = defaultdict(set)
    author_ids = defaultdict(set)
    for i, chain in enumerate(cif.get(prefix + "pdb_strand_id", [])):
        if chain != chain_id:
            continue
        pos = int(cif[prefix + "seq_id"][i])
        slots[pos].add(protein_letters_3to1_extended.get(cif[prefix + "mon_id"][i], "X"))
        for field in ("pdb_seq_num", "auth_seq_num"):
            numbers = cif.get(prefix + field)
            if numbers and numbers[i].lstrip("-").isdigit():
                codes = cif.get(prefix + "pdb_ins_code")
                code = codes[i] if codes and codes[i] not in {".", "?"} else ""
                author_ids[pos].add((int(numbers[i]), code))
                break

    entities = set()
    atom_prefix = "_atom_site."
    model_numbers = cif.get(atom_prefix + "pdbx_PDB_model_num")
    for i, chain in enumerate(cif[atom_prefix + "auth_asym_id"]):
        if chain != chain_id or (model_numbers and model_numbers[i] != model_numbers[0]):
            continue
        label_ids = cif.get(atom_prefix + "label_seq_id")
        if not label_ids or not label_ids[i].isdigit():
            continue
        pos = int(label_ids[i])
        entity_ids = cif.get(atom_prefix + "label_entity_id")
        if entity_ids:
            entities.add(entity_ids[i])
        number = cif[atom_prefix + "auth_seq_id"][i]
        if number.lstrip("-").isdigit():
            code = cif[atom_prefix + "pdbx_PDB_ins_code"][i]
            author_ids[pos].add((int(number), code if code not in {".", "?"} else ""))
    for i, entity in enumerate(cif.get("_entity_poly_seq.entity_id", [])):
        if entities == {entity}:
            pos = int(cif["_entity_poly_seq.num"][i])
            slots[pos].add(protein_letters_3to1_extended.get(cif["_entity_poly_seq.mon_id"][i], "X"))
    if not slots:
        # Some exports provide only the canonical one-letter polymer sequence.
        sequences = cif.get("_entity_poly.pdbx_seq_one_letter_code_can", [])
        for entity, sequence in zip(cif.get("_entity_poly.entity_id", []), sequences):
            if entities == {entity}:
                for pos, letter in enumerate("".join(sequence.split()).upper(), 1):
                    slots[pos].add(letter)
    if not slots:
        return _observed_sequence(chain_id, observed)
    sequence, ids = [], []
    for pos in range(1, max(slots) + 1):
        letters, keys = slots[pos], author_ids[pos]
        sequence.append(next(iter(letters)) if len(letters) == 1 else "X")
        ids.append(next(iter(keys)) if len(letters) == len(keys) == 1 else None)
    return ChainSequence(chain_id, "".join(sequence), tuple(ids))


def _observed_sequence(chain_id, observed):
    """Build a chain sequence from coordinate records alone.

    Args:
        chain_id: Author chain ID.
        observed: Ordered pairs of author residue IDs and one-letter codes.

    Returns:
        A coordinate-only chain sequence in the order of the supplied residues.
    """
    return ChainSequence(chain_id, "".join(aa for _, aa in observed),
                         tuple(key for key, _ in observed), observed_only=True)


def read_chain_sequence(path: str | Path, chain_id: str) -> ChainSequence:
    """Build the MSA query and author residue mapping for one chain.

    Args:
        path: Path to a PDB or mmCIF structure.
        chain_id: Author ID of the chain to read from the first model.

    Returns:
        A chain sequence and position map based on the declared polymer
        sequence, or on observed residues when no declared sequence is available.

    Raises:
        ValueError: The chain is missing from the first model or contains no
            amino acid coordinates.
    """
    path = Path(path)
    model = _first_model(path)
    if chain_id not in model:
        raise ValueError(f"Chain {chain_id!r} is absent from the first model in {path}")
    observed = list(_sequence_residues(model[chain_id]))
    if not observed:
        raise ValueError(f"No protein coordinates for chain {chain_id!r} in {path}")
    if path.suffix.lower() in {".cif", ".mmcif"}:
        return _cif_chain_sequence(path, chain_id, observed)
    return _pdb_chain_sequence(path, chain_id, model.serial_num, observed)


def mapped_residues(mapping: ChainSequence, target: Chain) -> dict[int, Residue]:
    """Look up resolved target residues by their mapped query positions.

    Args:
        mapping: Query sequence and its author residue IDs.
        target: Coordinate chain containing the residues to look up.

    Returns:
        A dictionary from one-based query indices to residues found at the
        corresponding author numbers and insertion codes in the target chain.
    """
    mapped = {}
    for pos, key in enumerate(mapping.residue_ids, 1):
        if key is not None:
            number, code = key
            residue = target.child_dict.get((" ", number, code or " "))
            if residue is not None:
                mapped[pos] = residue
    return mapped


def _conformers(residue):
    """Yield the alternative conformers of a standard residue and their heavy atoms.

    Args:
        residue: Biopython residue, possibly with disordered identities or atoms.

    Yields:
        A sorting key, residue variant, and atom-name mapping. The key contains
        negative mean occupancy, alternate location ID, and residue name.
        Each mapping includes the atoms shared across conformers.
    """
    variants = residue.disordered_get_list() if residue.is_disordered() == 2 else [residue]
    for variant in variants:
        if variant.id[0] != " " or variant.resname not in protein_letters_3to1:
            continue
        groups = defaultdict(dict)
        for atom in variant.get_unpacked_list():
            if atom.element not in {"H", "D", "T"} and atom.occupancy != 0:
                groups[atom.altloc][atom.id] = atom
        shared = groups.pop(" ", {})
        for altloc, atoms in (groups or {" ": shared}).items():
            if atoms:
                occupancy = sum(a.occupancy for a in atoms.values()) / len(atoms)
                yield (-occupancy, altloc, variant.resname), variant, shared | atoms


def _protein_chain(model: Model, source_id: str | None, output_id: str) -> Chain:
    """Copy one observed heavy-atom conformer per standard residue in a chain.

    Args:
        model: Structure model containing the author chain.
        source_id: Author chain ID, or None to select an empty chain.
        output_id: ID to assign to the new chain.

    Returns:
        A chain retaining the original residue numbers and insertion codes.
        The highest mean occupancy wins, with ties broken by alternate location
        ID and residue name in lexical order. A missing source yields an empty chain.
    """
    chain = Chain(output_id)
    if source_id not in model:
        return chain
    for residue in model[source_id]:
        chosen = min(_conformers(residue), key=lambda item: item[0], default=None)
        if chosen is None:
            continue
        _, variant, atoms = chosen
        observed = Residue(variant.id, variant.resname, variant.segid)
        for atom in atoms.values():
            atom = atom.copy()
            atom.set_altloc(" ")
            atom.disordered_flag = 0
            observed.add(atom)
        chain.add(observed)
    return chain


def read_protein_chains(path: Path, chain_ids: tuple[str, ...]) -> tuple[Chain, ...]:
    """Read selected heavy-atom chains in request order at the input precision."""
    is_cif = path.suffix.lower() in {".cif", ".mmcif"}
    model = _first_model(path)
    chains = tuple(_protein_chain(model, chain_id, chain_id) for chain_id in chain_ids)
    # Biopython parses coordinates as float32. Recover the file precision
    # before applying the inclusive contact threshold or exporting to tools.
    if is_cif:
        cif = MMCIF2Dict(path)
        coordinates = np.array([cif[f"_atom_site.Cartn_{axis}"] for axis in "xyz"], dtype=float).T
        by_atom = dict(zip(cif["_atom_site.id"], coordinates))
    for chain in chains:
        for atom in chain.get_atoms():
            if is_cif:
                atom.set_coord(by_atom[str(atom.serial_number)])
            else:
                atom.set_coord(np.round(atom.coord.astype(float), 3))
    return chains


def read_chains(path: Path, chain_a: str, chain_b: str | None) -> tuple[Chain, Chain]:
    """Read target and partner chains from the first model of a selected assembly.

    Args:
        path: Path to the PDB or mmCIF assembly.
        chain_a: Author ID of the target chain.
        chain_b: Author ID of the partner chain, or None.

    Returns:
        The target and partner chains, renamed A and B, with heavy-atom
        coordinates at the precision of the input file. A missing chain is empty.
    """
    ids = (chain_a,) if chain_b is None else (chain_a, chain_b)
    target, *others = read_protein_chains(path, ids)
    partner = others[0] if others else Chain("B")
    target.id, partner.id = "A", "B"
    return target, partner

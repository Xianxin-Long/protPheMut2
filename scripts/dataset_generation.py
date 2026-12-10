"""Generate mutation features from a PDB or mmCIF assembly and a labeled mutation list."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(_ROOT))

from scripts.colabfold_runner import run_colabfold
from src.feature_calc.calc_biophys_feat import BiophysEncoder
from src.feature_calc.calc_dynamics_feat import DynamicsEncoder
from src.feature_calc.calc_energy_feat import EnergyEncoder
from src.feature_calc.calc_evol_feat import EvolEncoder, PairedConstruct
from src.feature_calc.calc_network_feat import NetworkEncoder
from src.feature_calc.calc_struct_feat import StructEncoder
from src.utils.direct_coupling_analysis import DCASettings
from src.utils.feature_schema import FEATURE_IDS
from src.utils.mutations import read_mutations
from src.utils.project_config import load_config
from src.utils.struct_chains import protein_chain_ids, read_chain_sequence


def _select_chains(available, target, partner):
    """Resolve automatic target and partner choices from the available chains.

    Args:
        available: Protein chain IDs from the first structure model.
        target: Author chain ID or 'auto' for the sole chain or chain A.
        partner: Author chain ID, None, or 'auto' for the sole remaining chain.

    Returns:
        The target ID and requested partner ID. An automatic partner resolves
        to None if only the target chain is present. An explicit partner ID
        passes through for the caller to check.

    Raises:
        ValueError: If no chains are available, the target is absent, or an
            automatic choice is ambiguous.
    """
    if not available:
        raise ValueError("The first structure model contains no protein chains")
    if target == "auto":
        if len(available) == 1:
            target = available[0]
        elif "A" in available:
            target = "A"
        else:
            raise ValueError(f"Select --target-chain from {available}")
    if target not in available:
        raise ValueError(f"Target chain {target!r} is absent. Available protein chains: {available}")
    remaining = [chain for chain in available if chain != target]
    if partner == "auto":
        if len(remaining) > 1:
            raise ValueError(f"Select --partner-chain from {remaining}, or set chains.chain_b to null")
        partner = next(iter(remaining), None)
    return target, partner


def _method_options(options):
    """Remove legacy per-method thread counts from feature options.

    Args:
        options: Configuration mapping for one feature calculation method.

    Returns:
        A new dictionary without max_workers, num_threads, or num_thread.
    """
    return {key: value for key, value in options.items() if key not in ("max_workers", "num_threads", "num_thread")}


def _evolution_features(records, queries, config, num_thread=1):
    """Search for wild-type alignments and score all evolutionary features.

    For one selected partner, E04 defaults to both full query sequences and
    all ColabFold paired rows. An explicit construct or row mask overrides
    the corresponding default.

    Args:
        records: Parsed mutation records in input order.
        queries: Target chain sequence followed by the optional partner chain.
        config: Feature configuration containing evolutionary settings and
            method defaults.
        num_thread: Thread count for each IQ-TREE or plmc fit.

    Returns:
        Mutation records with E01 through E04 scores, in input order.
    """
    evolution = config["evolution"]
    defaults = config["source_defaults"]["evolution"]
    construct = None
    if len(queries) == 2:
        target, partner = queries
        options = evolution.get("paired_construct")
        if options is None:
            construct = PairedConstruct(target.sequence, partner.sequence, b_start=1, b_end=len(partner.sequence))
        else:
            construct = PairedConstruct(**options)
    dca = DCASettings(
        identity_threshold=defaults["identity_threshold"], **_method_options(defaults["dca"] | evolution["dca"]),
    )
    with TemporaryDirectory(prefix="dataset-msa-") as msa_dir:
        folder = Path(msa_dir)
        fasta = folder / "query.fasta"
        fasta.write_text("".join(f">chain_{q.chain_id}\n{q.sequence}\n" for q in queries),
                         encoding="ascii")
        result, = run_colabfold(fasta, folder, predict_structure=False)
        paired = result["paired_a3m"] if construct is not None else None
        evo = EvolEncoder.from_a3m(
            records, result["unpaired_a3m"], paired, target_source="unpaired",
            msa_min_coverage=evolution["msa_min_coverage"], expected_target_sequence=queries[0].sequence,
            num_thread=num_thread,
            paired_construct=construct, verified_pairs=evolution.get("verified_pairs"),
            use_all_paired_rows=True, dca_settings=dca,
        )
    evo.encode()
    return evo.mutations


def generate_dataset(
    wt_structure: Path, mutations: Path, *, output: Path | None = None, config: dict | None = None,
    num_thread: int = 1,
) -> Path:
    """Calculate six feature groups and write a CSV in mutation-file order.

    Args:
        wt_structure: Wild-type PDB or mmCIF assembly.
        mutations: Two-column file of labels and substitutions in author
            residue numbering for the target chain.
        output: Destination CSV. Defaults to results/<structure stem>_features.csv.
        config: Feature and chain settings. None loads config/feature_calc.json.
        num_thread: Worker count for the network and FoldX encoders and thread
            count for each IQ-TREE or plmc fit. Feature groups run in sequence.

    Returns:
        Path to the CSV with a mutation column, the feature columns in schema
        order, and a label column.

    Raises:
        ValueError: If num_thread is not a positive integer, chain selection
            fails, a mutation row is malformed, or the encoders return
            different row counts.
    """
    if type(num_thread) is not int or num_thread < 1:
        raise ValueError("num_thread must be a positive integer")
    wt_structure = Path(wt_structure)
    output = Path(output) if output is not None else Path("results") / f"{wt_structure.stem}_features.csv"
    config = load_config("feature_calc") if config is None else config
    chains = config["chains"].copy()
    available = protein_chain_ids(wt_structure)
    chain_a, requested_partner = _select_chains(available, chains["chain_a"], chains["chain_b"])
    target = read_chain_sequence(wt_structure, chain_a)
    records = read_mutations(mutations, target=target)
    partner = None
    if requested_partner in available and requested_partner != chain_a:
        partner = read_chain_sequence(wt_structure, requested_partner)
    queries = [target, partner] if partner is not None else [target]
    chains.update(chain_a=chain_a, chain_b=partner.chain_id if partner is not None else None)
    defaults = config["source_defaults"]
    struct = defaults["structure"]
    encoders = [
        BiophysEncoder(records),
        StructEncoder(
            records, wt_structure, target, **chains,
            contact_radius=struct["contact_radius"],
            excluded_sequence_neighbors=struct["excluded_sequence_neighbors"],
            sasa_probe_radius=struct["sasa_probe_radius"], sasa_resolution=struct["sasa_resolution"],
        ),
        DynamicsEncoder(records, wt_structure, target, chain_a=chains["chain_a"],
                        **defaults["dynamics"]),
        NetworkEncoder(records, wt_structure, target, num_thread=num_thread,
                       **_method_options(defaults["network"])),
        EnergyEncoder(records, wt_structure, target, num_thread=num_thread, **chains,
                      **_method_options(defaults["foldx"]),
                      peptide_break_distance=struct["peptide_break_distance"]),
    ]
    feature_groups = []
    for encoder in encoders:
        encoder.encode()
        feature_groups.append(encoder.mutations)
    feature_groups.append(_evolution_features(records, queries, config, num_thread=num_thread))

    rows = []
    for features in zip(*feature_groups, strict=True):
        row = {}
        for record in features:
            row.update(record)
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(rows, columns=["mutation", *FEATURE_IDS, "label"]).to_csv(output, index=False)
    return output


def main() -> None:
    """Parse dataset paths, load the configuration and print the output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wt_structure", type=Path, help="Wild-type PDB or mmCIF assembly")
    parser.add_argument("mutations", type=Path, help="Two-column label and mutation file")
    parser.add_argument("-o", "--output", type=Path, help="Output CSV (default: results/<structure>_features.csv)")
    parser.add_argument("--target-chain", help="Author chain ID carrying the mutations")
    parser.add_argument("--partner-chain", help="Author chain ID of the interaction partner")
    parser.add_argument("--num-thread", "--num_thread", type=int, default=1,
                        help="Number of workers for network and FoldX, and threads per PLMC and IQ-TREE run (default: 1)")
    parser.add_argument("--config", type=Path, default=_ROOT / "config/feature_calc.json",
                        help="Feature configuration JSON (default: config/feature_calc.json)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.target_chain is not None:
        config["chains"]["chain_a"] = args.target_chain
    if args.partner_chain is not None:
        config["chains"]["chain_b"] = args.partner_chain
    print(generate_dataset(args.wt_structure, args.mutations, output=args.output, config=config,
                           num_thread=args.num_thread))


if __name__ == "__main__":
    main()

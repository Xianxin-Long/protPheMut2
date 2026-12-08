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
    """Resolve author chain IDs, requiring an explicit choice for ambiguous assemblies."""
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
    if partner is not None and partner not in remaining:
        raise ValueError(f"Partner chain {partner!r} must be a distinct protein chain in {available}")
    return target, partner


def generate_dataset(
    wt_structure: Path, mutations: Path, *, output: Path | None = None, config: dict | None = None,
) -> Path:
    """Search the WT chains once and write one feature row per input mutation, in file order."""
    wt_structure = Path(wt_structure)
    config = load_config("feature_calc") if config is None else config
    chains = config["chains"].copy()
    chains["chain_a"], chains["chain_b"] = _select_chains(
        protein_chain_ids(wt_structure), chains["chain_a"], chains["chain_b"],
    )
    target = read_chain_sequence(wt_structure, chains["chain_a"])
    records = read_mutations(mutations, target=target)
    queries = [target]
    if chains["chain_b"] is not None:
        queries.append(read_chain_sequence(wt_structure, chains["chain_b"]))
    evolution = config["evolution"]
    defaults = config["source_defaults"]
    struct = defaults["structure"]
    construct = evolution["paired_construct"]
    dca = DCASettings(
        identity_threshold=defaults["evolution"]["identity_threshold"],
        **defaults["evolution"]["dca"], **evolution["dca"],
    )
    with TemporaryDirectory(prefix="dataset-msa-") as msa_dir:
        folder = Path(msa_dir)
        fasta = folder / "query.fasta"
        fasta.write_text("".join(f">chain_{q.chain_id}\n{q.sequence}\n" for q in queries),
                         encoding="ascii")
        result, = run_colabfold(fasta, folder, predict_structure=False)
        paired = result["paired_a3m"] if len(queries) == 2 and construct is not None else None
        evo = EvolEncoder.from_a3m(
            records, result["unpaired_a3m"], paired, target_source="unpaired",
            msa_min_coverage=evolution["msa_min_coverage"], expected_target_sequence=target.sequence,
            paired_construct=PairedConstruct(**construct) if construct else None,
            verified_pairs=evolution["verified_pairs"], dca_settings=dca,
            alpha=defaults["evolution"]["alpha"],
        )
    encoders = [
        evo,
        BiophysEncoder(records),
        StructEncoder(
            records, wt_structure, target, **chains,
            contact_radius=struct["contact_radius"],
            excluded_sequence_neighbors=struct["excluded_sequence_neighbors"],
            sasa_probe_radius=struct["sasa_probe_radius"], sasa_resolution=struct["sasa_resolution"],
        ),
        DynamicsEncoder(records, wt_structure, target, chain_a=chains["chain_a"],
                        **defaults["dynamics"]),
    ]
    for encoder in encoders:
        encoder.encode()

    with TemporaryDirectory(prefix="dataset-foldx-") as run_dir:
        energy = EnergyEncoder(records, wt_structure, target, **chains, **defaults["foldx"],
                               peptide_break_distance=struct["peptide_break_distance"])
        energy.encode(run_dir=run_dir)
        network = NetworkEncoder(records, run_dir, tool_sites=energy.tool_sites, **defaults["network"])
        network.encode()
    encoders.extend((energy, network))

    rows = []
    for features in zip(*(encoder.mutations for encoder in encoders), strict=True):
        row = {}
        for record in features:
            row.update(record)
        rows.append(row)

    output = Path(output) if output is not None else Path("results") / f"{wt_structure.stem}_features.csv"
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
    parser.add_argument("--config", type=Path, default=_ROOT / "config/feature_calc.json",
                        help="Feature configuration JSON (default: config/feature_calc.json)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.target_chain is not None:
        config["chains"]["chain_a"] = args.target_chain
    if args.partner_chain is not None:
        config["chains"]["chain_b"] = args.partner_chain
    print(generate_dataset(args.wt_structure, args.mutations, output=args.output, config=config))


if __name__ == "__main__":
    main()

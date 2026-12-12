"""Export paired and unpaired A3M files and the best PDB with local ColabFold.

MSA searches use UniRef only. Other settings follow the AlphaFold2 notebook
defaults checked on 2026-11-03. Predictions use the CPU on macOS and CUDA on
Linux and Windows (WSL). An existing A3M and cached model weights allow
offline prediction.

Examples:
    Run these commands from the project root with a query FASTA file:

        python scripts/colabfold_runner.py query.fasta results/query
        python scripts/colabfold_runner.py query.fasta results/query --msa-only
        python scripts/colabfold_runner.py --help

    To choose an output prefix from Python:

        from scripts.colabfold_runner import run_colabfold
        files = run_colabfold("query.fasta", "results/query", name="query_wt")
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(_ROOT))

from src.utils.project_config import load_config


_ENV = _ROOT / "tools" / "localcolabfold" / ".venv"
_WEIGHTS = _ROOT / "tools" / "localcolabfold" / "weights"
_DEFAULTS = {
    "initial_guess": None, "model_type": "auto",
    "msa_mode": "mmseqs2_uniref", "use_templates": False,
    "custom_template_path": None, "custom_template_cache_path": None,
    "keep_existing_results": False, "rank_by": "auto",
    "pair_mode": "unpaired_paired", "pairing_strategy": "greedy",
    "host_url": "https://api.colabfold.com", "zip_results": False,
    "save_single_representations": False, "save_pair_representations": False,
    "jobname_prefix": None, "save_all": False,
    "save_recycles": False, "use_dropout": False, "use_gpu_relax": False,
    "pdb_hit_file": None, "local_pdb_path": None, "use_cluster_profile": True,
    "calc_extra_ptm": False, "use_probs_extra": True,
    "max_template_date": "2100-01-01",
    "use_fuse": True, "use_bfloat16": True, "use_fast_kernels": False,
    "kernel_backend": "auto", "compile_mode": "tuned", "max_msa": None,
}


def run_colabfold(input_path: str | Path, output_path: str | Path,
                 predict_structure: bool = True,
                 name: str | None = None) -> list[dict[str, str | None]]:
    """Generate or reuse an MSA and optionally predict the structure locally.

    ColabFold runs in a separate worker process with its own JAX and HTTP
    settings. Model parameters and HTTP timeouts come from config/prep.json.
    The worker uses ColabFold's serializer to write a complete query and
    chain metadata for each MSA category. All unpaired rows share one file.
    A category without homologs contains only the query.

    Args:
        input_path: Query FASTA (.fasta, .fa, or .faa), CSV/TSV with id and
            sequence columns, or an existing A3M. In a table, separate chains
            with ':'. Exactly two FASTA records form one complex in input
            order, joined in memory. An existing A3M skips the remote search.
        output_path: Directory for <query>_paired.a3m, <query>_unpaired.a3m,
            and optionally <query>.pdb. Existing alignment files are replaced.
        predict_structure: If True, run the configured models in a temporary
            directory and export the top-ranked PDB. False generates only
            alignments, requires no GPU, and leaves any existing PDB in place.
        name: Optional filename prefix. A single query uses this name and
            multiple queries use <name>_<query>. Unsupported characters become
            underscores. By default, FASTA and A3M inputs use the filename
            stem, and tables use the id column. FASTA inputs with more than two
            records use <stem>_1, <stem>_2, and so on.

    Returns:
        A list in input order. Each dictionary contains the query name under
        'name', absolute alignment paths under 'paired_a3m' and 'unpaired_a3m',
        and an absolute path or None under 'pdb'.

    Raises:
        TypeError: If predict_structure is not a bool or name is neither a
            string nor None.
        FileNotFoundError: If the input path does not exist.
        ValueError: If the input format, query data, or output names are
            invalid, or output_path points to a file.
        RuntimeError: If the local ColabFold Python environment is missing on
            a non-Windows platform.
        subprocess.CalledProcessError: If the worker exits with an error.
    """
    if not isinstance(predict_structure, bool):
        raise TypeError("predict_structure must be True or False")
    if name is not None and not isinstance(name, str):
        raise TypeError("name must be a string or None")
    prefix = _safe_name(name) if name is not None else None
    source = Path(input_path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("input_path must be a file")
    output = Path(output_path).expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise ValueError("output_path must be a directory")
    # Preflight input before starting the installed runtime or a web request.
    _name_queries(_read_queries(source), prefix)
    dispatch = _ROOT / ".cache" / "colabfold-dispatch"
    dispatch.mkdir(parents=True, exist_ok=True)
    worker_code = (
        "import json,sys; from pathlib import Path; "
        "from scripts.colabfold_runner import _run_local; "
        "r=_run_local(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='1',json.loads(sys.argv[5])); "
        "Path(sys.argv[4]).write_text(json.dumps(r),encoding='utf-8')"
    )
    with tempfile.TemporaryDirectory(prefix="call-", dir=dispatch) as temporary:
        reply = Path(temporary) / "result.json"
        arguments = [str(source), str(output), "1" if predict_structure else "0", str(reply)]
        if os.name == "nt":
            command = ["wsl.exe", "-d", os.environ.get("COLABFOLD_WSL_DISTRO", "Ubuntu"),
                       "--cd", str(_ROOT), "--exec", _wsl_path(str(_ENV / "bin" / "python")),
                       "-c", worker_code, *[_wsl_path(value) for value in arguments], json.dumps(prefix)]
        else:
            python = _ENV / "bin" / "python"
            if not python.exists():
                raise RuntimeError(f"Installed ColabFold environment is missing: {python}")
            command = [str(python), "-c", worker_code, *arguments, json.dumps(prefix)]
        subprocess.run(command, cwd=_ROOT, check=True)
        results = json.loads(reply.read_text(encoding="utf-8"))
    return [{"name": record["name"], "paired_a3m": str(output / record["paired_a3m"]),
             "unpaired_a3m": str(output / record["unpaired_a3m"]),
             "pdb": str(output / record["pdb"]) if record["pdb"] else None}
            for record in results]


def _wsl_path(value):
    """Convert Windows drive paths to their WSL mount paths.

    Args:
        value: Command-line argument that may contain a Windows path.

    Returns:
        The argument with forward slashes and any drive rooted under /mnt.
    """
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", value)
    if match:
        return "/mnt/" + match[1].lower() + "/" + match[2].replace("\\", "/")
    return value.replace("\\", "/")


def _safe_name(name):
    """Normalize a query name for use in output filenames.

    Args:
        name: Proposed query name or output prefix.

    Returns:
        A filename component with unsupported characters replaced by underscores.
        Long names are shortened and given a hash suffix.

    Raises:
        ValueError: If the normalized name is empty, '.' or '..'.
    """
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name.strip())
    if not name or name in (".", ".."):
        raise ValueError("Query names must be nonempty filenames")
    if len(name) > 160:
        name = name[:150] + "_" + hashlib.sha1(name.encode()).hexdigest()[:8]
    return name


def _name_queries(records, prefix):
    """Assign output names and check for case-insensitive filename collisions.

    Args:
        records: Sequence of (query name, sequence, existing A3M) tuples.
        prefix: Optional name for a single query or prefix for multiple queries.

    Returns:
        Query tuples in input order with their assigned output names.

    Raises:
        ValueError: If the prefix is invalid or two output filenames overlap.
    """
    prefix = _safe_name(prefix) if prefix is not None else None
    renamed, seen = [], set()
    for query, sequence, msa in records:
        output_name = query if prefix is None else (
            prefix if len(records) == 1 else _safe_name(f"{prefix}_{query}")
        )
        filenames = [f"{output_name}_paired.a3m", f"{output_name}_unpaired.a3m",
                     f"{output_name}.pdb"]
        for filename in filenames:
            if filename.casefold() in seen:
                raise ValueError(f"Overlapping output filename: {filename}")
            seen.add(filename.casefold())
        renamed.append((output_name, sequence, msa))
    return renamed


def _read_queries(path):
    """Parse query records and assign filename-safe names.

    Args:
        path: FASTA, sequence CSV/TSV, or A3M input file.

    Returns:
        A list of (name, sequence, A3M path) tuples. Sequence inputs have a
        None path. An existing A3M has a None sequence. Exactly two FASTA
        records form a single query with colon-separated chains.

    Raises:
        ValueError: If the format is unsupported, the input contains no valid
            queries, a record is malformed, or query names collide.
    """
    is_fasta = path.suffix.lower() in (".fasta", ".fa", ".faa")
    if path.suffix.lower() == ".a3m":
        _check_a3m(path)
        return [(_safe_name(path.stem), None, path)]
    if path.suffix.lower() in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
            if not {"id", "sequence"}.issubset(reader.fieldnames or []):
                raise ValueError("CSV/TSV requires id and sequence columns")
            if {"a3mpath", "templatepath"}.intersection(reader.fieldnames or []):
                raise ValueError("Use sequence-only CSV/TSV, or an A3M file directly")
            queries = [(row["id"], row["sequence"], None) for row in reader]
    elif is_fasta:
        queries = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                fields = line[1:].split()
                if not fields:
                    raise ValueError("FASTA contains an empty >header")
                queries.append((fields[0], "", None))
            elif queries:
                name, sequence, _ = queries[-1]
                queries[-1] = (name, sequence + line, None)
            else:
                raise ValueError("FASTA sequence appeared before its >header")
    else:
        raise ValueError("Input must be FASTA, CSV/TSV or A3M")
    normalized, seen = [], set()
    for index, (name, sequence, msa) in enumerate(queries, start=1):
        if is_fasta:
            name = path.stem if len(queries) <= 2 else f"{path.stem}_{index}"
        name = _safe_name(name or "")
        sequence = "".join((sequence or "").split()).upper()
        if not re.fullmatch(r"[A-Z]+(?::[A-Z]+)*", sequence):
            raise ValueError(f"Invalid amino-acid sequence: {name!r}")
        # Two FASTA chains intentionally share one output name; they are
        # combined below after each sequence has been validated separately.
        if name.casefold() in seen and not (is_fasta and len(queries) == 2):
            raise ValueError(f"Duplicate query filename: {name}")
        seen.add(name.casefold())
        normalized.append((name, sequence, msa))
    if not normalized:
        raise ValueError("Input contains no queries")
    if is_fasta and len(normalized) == 2:
        return [(normalized[0][0], ":".join(record[1] for record in normalized), None)]
    return normalized


def _check_a3m(path):
    """Validate the sequence in the first A3M record.

    Args:
        path: Alignment file whose first record contains the query.

    Raises:
        ValueError: If the query is empty or contains characters other than
            ASCII letters and gap markers.
    """
    sequence, started = [], False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith(">"):
            if started:
                break
            started = True
        elif started and line and not line.startswith("#"):
            sequence.append(line)
    if not sequence or not re.fullmatch(r"[A-Za-z-]+", "".join(sequence)):
        raise ValueError(f"Invalid or empty A3M query: {path}")


def _configure_runtime(predict_structure, http):
    """Configure the ColabFold worker's JAX backend and HTTP requests.

    Args:
        predict_structure: Whether the worker will predict structures.
        http: Settings with connection and read timeouts in seconds.

    Raises:
        RuntimeError: If prediction requires CUDA and JAX selects another backend.
    """
    use_cuda = predict_structure and sys.platform != "darwin"
    os.environ["JAX_PLATFORMS"] = "cuda,cpu" if use_cuda else "cpu"
    if predict_structure and not use_cuda:
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_ROOT / ".cache" / "colabfold-jax"))
    os.environ.setdefault("TF_FORCE_UNIFIED_MEMORY", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("XDG_CACHE_HOME", str(_ROOT / ".cache"))
    import socket
    import requests
    import urllib3.util.connection
    if os.environ.get("COLABFOLD_FORCE_IPV4", "1") != "0":
        urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET
    original_request = requests.sessions.Session.request
    timeout = (http["connect_timeout_seconds"], http["read_timeout_seconds"])

    def request_with_timeout(self, method, url, **kwargs):
        """Send an HTTP request using the worker's configured timeouts.

        Args:
            method: HTTP method to send.
            url: Request URL.
            **kwargs: Additional request options. The worker overrides timeout.

        Returns:
            The response from the original session request.
        """
        kwargs["timeout"] = timeout
        return original_request(self, method, url, **kwargs)

    requests.sessions.Session.request = request_with_timeout
    if predict_structure:
        import jax
        if use_cuda and jax.default_backend() not in ("gpu", "cuda"):
            raise RuntimeError("CUDA GPU is unavailable; refusing CPU structure prediction")
        print(f"Local prediction device: {jax.devices()[0]}", flush=True)


@contextmanager
def _server_lock():
    """Serialize ColabFold runs that share the project's MSA server lock.

    Yields:
        None while the current process holds the exclusive file lock.
    """
    import fcntl
    lock = _ROOT / "tmp" / "msa-server.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _copy_atomic(source, destination):
    """Copy a file into place atomically, creating its parent directory as needed.

    Args:
        source: File whose contents will be copied.
        destination: Final path for the copy.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".colabfold-", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_msa_categories(result, work, name):
    """Serialize each complete MSA category to a separate A3M file.

    Args:
        result: ColabFold's unpaired and paired alignments, unique chain
            sequences, chain cardinalities, and template data.
        work: Directory for the paired and unpaired files.
        name: Query name used as the prefix for both output files.
    """
    from colabfold.input import msa_to_str
    unpaired, paired, sequences, cardinality, _ = result
    query_only = [f">{101 + index}\n{sequence}\n"
                  for index, sequence in enumerate(sequences)]
    has_rows = lambda msa: msa is not None and any(chunk.strip() for chunk in msa)
    categories = {
        "paired": (None, paired if has_rows(paired) else query_only),
        # The query-only baseline makes the whole complex query available in
        # the first row. All unpaired rows stay in this one category file.
        "unpaired": (unpaired if has_rows(unpaired) else None, query_only),
    }
    for category, (unpaired_rows, paired_rows) in categories.items():
        text = msa_to_str(unpaired_rows, paired_rows, sequences, cardinality)
        target = work / f"{name}_{category}.a3m"
        target.write_bytes(text.encode("utf-8"))


@contextmanager
def _capture_msa_categories(work, name):
    """Capture whole alignment categories from ColabFold's MSA providers.

    Args:
        work: Directory for the captured A3M files.
        name: Query name used in the output filenames.

    Yields:
        None while the wrappers are installed. The original providers are
        restored when the context exits.
    """
    import colabfold.batch as batch
    originals = {}

    def capture(provider):
        """Wrap a ColabFold provider to save the MSA categories it returns.

        Args:
            provider: ColabFold function that produces the MSA and template data.

        Returns:
            A wrapper with the same calling convention and result.
        """
        def wrapped(*args, **kwargs):
            """Save this query's alignment files and return the provider result.

            Args:
                *args: Positional arguments for the provider.
                **kwargs: Keyword arguments for the provider.

            Returns:
                The provider's original MSA and template data.
            """
            result = provider(*args, **kwargs)
            _write_msa_categories(result, work, name)
            return result
        return wrapped

    try:
        for attribute in ("get_msa_and_templates", "unserialize_msa"):
            originals[attribute] = getattr(batch, attribute)
            setattr(batch, attribute, capture(originals[attribute]))
        yield
    finally:
        for attribute, provider in originals.items():
            setattr(batch, attribute, provider)


def _best_prediction(work, name, result, options):
    """Find the best model after checking that the ranked outputs are complete.

    Args:
        work: Directory containing the query's PDB files and completion marker.
        name: Query name used in output filenames.
        result: ColabFold result dictionary containing the model rankings.
        options: Model and seed counts, early-stop score, and relaxation count.

    Returns:
        Path to the best relaxed PDB if relaxation was requested, otherwise
        the best unrelaxed PDB. Returns None for missing or inconsistent
        output. A partial ranking is accepted when stop_at_score is below 100.
    """
    ranks = result["rank"][0] if result["rank"] else []
    expected = options["num_models"] * options["num_seeds"]
    if not 0 < len(ranks) <= expected or len(set(ranks)) != len(ranks):
        return None
    if len(ranks) < expected and options["stop_at_score"] >= 100:
        return None
    if not (work / f"{name}.done.txt").is_file():
        return None
    for rank in ranks:
        pdb = work / f"{name}_unrelaxed_{rank}.pdb"
        if not pdb.is_file() or not pdb.stat().st_size:
            return None
    kind = "relaxed" if options["num_relax"] > 0 else "unrelaxed"
    best = work / f"{name}_{kind}_{ranks[0]}.pdb"
    return best if best.is_file() and best.stat().st_size else None


def _run_local(source, output, predict_structure, name=None):
    """Run ColabFold in the worker and export the requested files for each query.

    Args:
        source: Query input file in FASTA, CSV, TSV, or A3M format.
        output: Directory for the exported alignments and predicted structures.
        predict_structure: Whether to export the best-ranked PDB for each query.
        name: Optional output name for one query or prefix for multiple queries.

    Returns:
        One dictionary per query with its name, paired and unpaired A3M
        filenames, and a PDB filename or None for an MSA-only run.

    Raises:
        ValueError: If the input, output names, model settings, or A3M query
            sequences are invalid.
        RuntimeError: If the runtime is incompatible or a run fails to produce
            its required files.
    """
    from importlib.metadata import version
    records = _name_queries(_read_queries(source), name)
    if version("colabfold") != "1.6.3":
        raise RuntimeError("Notebook defaults were verified for installed ColabFold 1.6.3")
    settings = load_config("prep")
    _configure_runtime(predict_structure, settings["colabfold_http"])
    from colabfold.batch import get_queries, run, set_model_type
    from colabfold.download import download_alphafold_params
    from colabfold.utils import setup_logging
    work_root = _ROOT / ".cache" / "colabfold-runs"
    work_root.mkdir(parents=True, exist_ok=True)
    exported = []
    with tempfile.TemporaryDirectory(prefix="run-", dir=work_root) as temporary:
        for index, (name, sequence, existing_msa) in enumerate(records):
            work = Path(temporary) / str(index)
            work.mkdir()
            if existing_msa:
                query_path = work / f"{name}.a3m"
                shutil.copyfile(existing_msa, query_path)
                queries, is_complex = get_queries(query_path)
                queries = [(name, *query[1:]) for query in queries]
            else:
                # Match ColabFold's get_queries result without a CSV round trip.
                chains = sequence.split(":")
                is_complex = len(chains) > 1
                queries = [(name, chains if is_complex else chains[0], None, None)]
            options = {**_DEFAULTS, **settings["colabfold"]}
            options["model_order"] = list(options["model_order"])
            options["skip_output"] = ["plots", "pae_json"]
            options["model_type"] = set_model_type(is_complex, "auto")
            if predict_structure:
                model_order = options["model_order"]
                if (any(type(i) is not int or not 1 <= i <= 5 for i in model_order)
                        or len(set(model_order)) != len(model_order)):
                    raise ValueError("colabfold.model_order must contain distinct AlphaFold model IDs from 1 to 5")
                if type(options["num_models"]) is not int or not 1 <= options["num_models"] <= len(model_order):
                    raise ValueError("colabfold.num_models must be between 1 and the length of model_order")
                if type(options["num_seeds"]) is not int or options["num_seeds"] < 1:
                    raise ValueError("colabfold.num_seeds must be positive")
            else:
                options["num_models"] = 0
            setup_logging(work / "log.txt")
            if predict_structure:
                download_alphafold_params(options["model_type"], _WEIGHTS)
            with _server_lock(), _capture_msa_categories(work, name):
                result = run(queries=queries, result_dir=work, is_complex=is_complex,
                             data_dir=_WEIGHTS, user_agent="colabfold/local-function/1.6.3",
                             prediction_callback=None, feature_dict_callback=None, **options)
            a3m = work / f"{name}.a3m"
            best = _best_prediction(work, name, result, options) if predict_structure else None
            if not a3m.is_file() or not a3m.stat().st_size or (predict_structure and best is None):
                details = (work / "log.txt").read_text(encoding="utf-8")[-5000:]
                raise RuntimeError(f"ColabFold did not finish query {name}:\n{details}")
            _check_a3m(a3m)
            category_files = [work / f"{name}_{category}.a3m"
                              for category in ("paired", "unpaired")]
            for path in category_files:
                if not path.is_file():
                    raise RuntimeError(f"ColabFold MSA category was not captured: {path.name}")
                _check_a3m(path)
            for path in category_files:
                _copy_atomic(path, output / path.name)
            if best is not None:
                _copy_atomic(best, output / f"{name}.pdb")
            exported.append({"name": name, "paired_a3m": f"{name}_paired.a3m",
                             "unpaired_a3m": f"{name}_unpaired.a3m",
                             "pdb": f"{name}.pdb" if predict_structure else None})
    return exported


def main(argv: list[str] | None = None) -> int:
    """Run ColabFold from the command line and print the exported file paths.

    Args:
        argv: Arguments after the program name. None uses the process arguments.

    Returns:
        Zero after all query results have been printed.

    Raises:
        SystemExit: If help is requested, arguments are invalid, the run
            fails, or the user interrupts it.
    """
    parser = argparse.ArgumentParser(
        description="Generate paired/unpaired A3M files and predict the best PDB with local ColabFold.",
        epilog=(
            "Exactly two FASTA records are joined in memory as one complex. "
            "FASTA output names default to the input filename stem, not its headers. "
            "On Windows, the installed WSL ColabFold environment is used automatically."
        ),
    )
    parser.add_argument(
        "input_path", type=Path,
        help="input FASTA (.fasta/.fa/.faa), sequence CSV/TSV, or existing A3M file",
    )
    parser.add_argument("output_path", type=Path, help="directory for exported A3M and PDB files")
    parser.add_argument(
        "--msa-only", action="store_true",
        help="generate only MSA files; by default also predict structure (CPU on macOS, CUDA elsewhere)",
    )
    parser.add_argument(
        "--name", help="override the output prefix (default for FASTA: input filename without extension)",
    )
    args = parser.parse_args(argv)
    try:
        results = run_colabfold(
            args.input_path, args.output_path,
            predict_structure=not args.msa_only, name=args.name,
        )
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"{parser.prog}: error: ColabFold worker exited with status {exc.returncode}\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"{parser.prog}: interrupted\n")
    for record in results:
        print(f"{record['name']}:")
        for category in ("paired_a3m", "unpaired_a3m", "pdb"):
            if record[category] is not None:
                print(f"  {category}: {record[category]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

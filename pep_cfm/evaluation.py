"""Local peptide diversity and optional NetMHCpan evaluation."""

import csv
import math
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
STRONG_RANK = 0.5


def read_generated(path: Path) -> dict[str, list[str]]:
    """Read generated peptide-HLA rows, preserving duplicates and empty sequences."""
    grouped: dict[str, list[str]] = defaultdict(list)
    with path.open() as file:
        for line_number, line in enumerate(file, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not fields[1]:
                raise ValueError(f"{path}:{line_number}: expected peptide and HLA columns")
            grouped[fields[1]].append(fields[0])
    if not grouped:
        raise ValueError(f"{path}: generated file is empty")
    return dict(grouped)


def positional_entropy(peptides: list[str]) -> list[float]:
    """Calculate Shannon entropy in bits at each peptide position."""
    if not peptides:
        raise ValueError("Cannot calculate entropy for an empty peptide list")
    values = []
    for position in range(9):
        counts = Counter(peptide[position] for peptide in peptides if len(peptide) > position)
        total = sum(counts.values())
        values.append(
            math.fsum(-(count / total) * math.log2(count / total) for count in counts.values())
            if total
            else 0.0
        )
    return values


def write_entropy(generated: Path) -> None:
    """Write per-allele and mean positional entropy to a sibling CSV file."""
    grouped = read_generated(generated)
    rows = {allele: positional_entropy(peptides) for allele, peptides in grouped.items()}
    means = [
        math.fsum(values) / len(values)
        for values in zip(*rows.values(), strict=True)
    ]
    with (generated.parent / "positional_entropy.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["hla", *(f"P{index}" for index in range(1, 10))])
        writer.writerows((allele, *values) for allele, values in rows.items())
        writer.writerow(["mean", *means])


def _run_netmhcpan(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"NetMHCpan exited with status {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result


def _predict(executable: Path, allele: str, peptides: list[str], work_dir: Path) -> list[tuple[str, float]]:
    if not peptides:
        return []
    input_file = work_dir / "peptides.txt"
    output_file = work_dir / "predictions.xls"
    input_file.write_text("\n".join(peptides) + "\n")
    output_file.unlink(missing_ok=True)
    result = _run_netmhcpan(
        [
            str(executable),
            "-p",
            "-f",
            str(input_file),
            "-a",
            allele,
            "-xls",
            "-xlsfile",
            str(output_file),
        ]
    )
    if not output_file.is_file():
        raise RuntimeError(
            f"NetMHCpan produced no results for {allele}:\n{result.stdout}\n{result.stderr}"
        )
    with output_file.open(newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        next(reader)
        headers = next(reader)
        peptide_column = headers.index("Peptide")
        rank_column = headers.index("EL_Rank")
        predictions = [(row[peptide_column], float(row[rank_column])) for row in reader if row]
    if Counter(peptide for peptide, _ in predictions) != Counter(peptides):
        raise ValueError(f"NetMHCpan returned missing or unexpected predictions for {allele}")
    if any(not math.isfinite(rank) or not 0 <= rank <= 100 for _, rank in predictions):
        raise ValueError(f"NetMHCpan returned an invalid EL rank for {allele}")
    return predictions


def evaluate_netmhcpan(
    generated: Path,
    output_dir: Path,
    executable: Path,
    alleles: list[str],
    samples_per_hla: int,
    label: str,
) -> None:
    """Write per-allele and overall binding metrics using a local NetMHCpan executable."""
    if not executable.is_file():
        raise ValueError(f"NetMHCpan executable does not exist: {executable}")
    if not executable.stat().st_mode & 0o111:
        raise ValueError(f"NetMHCpan is not executable: {executable}")
    if output_dir.exists():
        raise ValueError(f"Evaluation output directory already exists: {output_dir}")
    grouped = read_generated(generated)
    if set(grouped) != set(alleles):
        raise ValueError("Generated HLA alleles do not match the requested alleles")
    for allele in alleles:
        if len(grouped[allele]) != samples_per_hla:
            raise ValueError(
                f"Expected {samples_per_hla} samples for {allele}, got {len(grouped[allele])}"
            )
    supported = _run_netmhcpan([str(executable), "-listMHC"]).stdout.splitlines()
    missing = set(alleles) - set(supported)
    if missing:
        raise ValueError(f"NetMHCpan does not support: {', '.join(sorted(missing))}")

    output_dir.mkdir(parents=True, exist_ok=False)
    per_hla: list[dict[str, object]] = []
    total_strong = 0
    with tempfile.TemporaryDirectory() as temp_dir:
        with (output_dir / "predictions.tsv").open("x", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(["hla", "peptide", "el_rank"])
            for allele in alleles:
                peptides = [
                    peptide
                    for peptide in grouped[allele]
                    if len(peptide) in (8, 9, 10, 11) and set(peptide) <= AMINO_ACIDS
                ]
                predictions = _predict(executable, allele, peptides, Path(temp_dir))
                writer.writerows((allele, peptide, rank) for peptide, rank in predictions)
                strong = sum(rank < STRONG_RANK for _, rank in predictions)
                total_strong += strong
                per_hla.append(
                    {
                        "checkpoint": label,
                        "hla": allele,
                        "attempts": samples_per_hla,
                        "valid": len(peptides),
                        "unique_valid": len(set(peptides)),
                        "strong_binders": strong,
                        "strong_fraction": strong / samples_per_hla,
                    }
                )
    summary = [
        {
            "checkpoint": label,
            "mean_strong_binders_per_hla": total_strong / len(alleles),
            "strong_fraction": total_strong / (len(alleles) * samples_per_hla),
        }
    ]
    for filename, rows in (
        ("per_hla_metrics.csv", per_hla),
        ("summary.csv", summary),
    ):
        with (output_dir / filename).open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

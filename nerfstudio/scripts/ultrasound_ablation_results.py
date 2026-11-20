"""Fail-closed acceptance and paper-table export for the unified ablation matrix.

This command never trains or evaluates a model.  It consumes a run index whose
receipts were produced by :mod:`nerfstudio.pipelines.ultrasound` and writes
paper-facing TSV sources only after all 270 results pass the frozen contract.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from nerfstudio.configs.ultrasound_ablation_protocol import (
    DATA_ROOT,
    all_tasks,
    config_for_task,
    load_plan,
    scientific_hash,
)

PAPER_LABELS = {
    "joint": {},
    "afgm": {"MP": "MP", "MG-S": "MG-S", "MG-A": "MG-A", "AFGM": "AFGM"},
    "plgr": {
        "Plane": "Plane",
        "Fixed": "Fixed",
        "Adaptive": "Adaptive",
        "Fixed+Simple": "Fixed + Simple",
        "Fixed+Full": "Fixed + Full",
    },
    "cgas": {
        "GD": "GD + AP",
        "RGD": "RGD",
        "RGD+OP": "RGD + AP",
        "RGD+LP": "RGD + LP",
        "Full CGAS": "Full CGAS",
    },
}


STRUCTURAL_CONTRASTS = {
    "joint": [
        ("AFGM", "A0P0C0", "A1P0C0"),
        ("AFGM", "A0P0C1", "A1P0C1"),
        ("AFGM", "A0P1C0", "A1P1C0"),
        ("AFGM", "A0P1C1", "A1P1C1"),
        ("PLGR", "A0P0C0", "A0P1C0"),
        ("PLGR", "A1P0C0", "A1P1C0"),
        ("PLGR", "A0P0C1", "A0P1C1"),
        ("PLGR", "A1P0C1", "A1P1C1"),
        ("CGAS", "A0P0C0", "A0P0C1"),
        ("CGAS", "A1P0C0", "A1P0C1"),
        ("CGAS", "A0P1C0", "A0P1C1"),
        ("CGAS", "A1P1C0", "A1P1C1"),
    ],
    "afgm": [("pose", "MP", "MG-S"), ("pose", "MP", "MG-A"), ("pose", "MP", "AFGM")],
    "plgr": [
        ("local", "Plane", "Fixed"),
        ("local", "Fixed", "Adaptive"),
        ("global", "Fixed", "Fixed+Simple"),
        ("global", "Fixed+Simple", "Fixed+Full"),
    ],
    "cgas": [
        ("densification", "GD", "RGD+OP"),
        ("pruning", "RGD", "RGD+OP"),
        ("pruning", "RGD+OP", "RGD+LP"),
        ("pruning", "RGD+LP", "Full CGAS"),
    ],
}


METRIC_DIRECTIONS = {
    "psnr": ("higher", 1),
    "l1": ("lower", -1),
    "ssim": ("higher", 1),
    "lpips": ("lower", -1),
    "dists": ("lower", -1),
    "gmsd": ("lower", -1),
    "num_gaussians": ("lower_complexity", -1),
}


def _parser_identity(cfg, manifest_sha256: str) -> str:
    parser = cfg.pipeline.datamanager.dataparser
    value: dict[str, Any] = {
        "manifest_sha256": manifest_sha256,
        "pose_mode": parser.pose_mode,
        "canonical_spacing_mm": parser.canonical_spacing_mm,
        "canonical_axis": parser.canonical_axis,
        "canonical_reference_frame_id": parser.canonical_reference_frame_id,
        "pose_validation": parser.pose_validation,
    }
    if parser.canonical_spacing_mode != "uniform":
        value["canonical_spacing_mode"] = parser.canonical_spacing_mode
        value["canonical_spacing_scale"] = parser.canonical_spacing_scale
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def expected_contracts() -> dict[str, dict[str, Any]]:
    """Build the exact receipt contract from the same configs used for training."""
    plan = load_plan()
    result = {}
    for task in all_tasks(plan):
        manifest_path = DATA_ROOT / task.dataset / plan["dataset_version"] / task.sweep / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        cfg = config_for_task(task, Path("/tmp/add-ablation-contract"))
        result[task.task_id] = {
            "family": task.family,
            "dataset": task.dataset,
            "sweep": task.sweep,
            "variant": task.variant,
            "consumers": list(task.consumers),
            "settings": task.options,
            "step": plan["iterations"] - 1,
            "dataset_version": plan["dataset_version"],
            "manifest_sha256": manifest_sha256,
            "parser_identity_sha256": _parser_identity(cfg, manifest_sha256),
            "frame_ids": manifest["splits"]["test"]["frame_ids"],
            "metric_protocol": plan["metric_protocol"],
            "required_metrics": plan["metrics"],
            "scientific_config_sha256": cfg.pipeline.scientific_config_sha256,
        }
    return result


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _execution_signature(execution: dict[str, Any]) -> dict[str, Any]:
    return {
        "python": execution.get("python"),
        "torch": execution.get("torch"),
        "torch_path": execution.get("torch_path"),
        "cuda_runtime": execution.get("cuda_runtime"),
        "packages": execution.get("packages"),
        "sources": execution.get("sources"),
        "toolchain": execution.get("toolchain"),
    }


def _validate_execution(receipt: dict[str, Any], common_signature: dict[str, Any] | None) -> dict[str, Any]:
    execution = receipt.get("execution", {})
    signature = _execution_signature(execution)
    for name in ("nerfstudio", "gsplat"):
        source = execution.get("sources", {}).get(name, {})
        if source.get("dirty") is not False or not source.get("commit") or not source.get("tree_sha256"):
            raise ValueError(f"evaluation source {name} is not a clean, frozen identity")
    chain = receipt.get("training_execution_chain")
    if not isinstance(chain, list) or not chain:
        raise ValueError("missing training execution chain")
    if any(_execution_signature(item) != signature for item in chain):
        raise ValueError("training/evaluation execution identities differ")
    if common_signature is not None and signature != common_signature:
        raise ValueError("execution identity differs from another matrix result")
    return signature


def _validate_per_frame(path: Path, contract: dict[str, Any], metrics: dict[str, Any]) -> None:
    per_frame = path.parent / "per-frame.csv"
    if not per_frame.is_file():
        raise ValueError(f"missing {per_frame}")
    with per_frame.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["frame_id"]) for row in rows] != contract["frame_ids"]:
        raise ValueError("per-frame IDs differ from the frozen test split")
    required = contract["required_metrics"]
    for metric in required:
        values = [float(row[metric]) for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite per-frame metric: {metric}")
        mean = statistics.fmean(values)
        if not math.isclose(mean, float(metrics[metric]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"receipt/per-frame mean mismatch: {metric}")


def validate_single_result(
    task_id: str,
    receipt_path: Path,
    contract: dict[str, Any] | None = None,
    common_signature: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fail closed on one completed run before a batch slot is reused."""
    plan = load_plan()
    contract = contract or expected_contracts()[task_id]
    if not receipt_path.is_file():
        raise ValueError(f"missing receipt for {task_id}: {receipt_path}")
    run_directory = receipt_path.parents[2]
    config_path = run_directory / "config.yml"
    checkpoint_path = run_directory / "nerfstudio_models" / f"step-{contract['step']:09d}.ckpt"
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise ValueError(f"{task_id}: missing final config or checkpoint")
    resolved_config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    if scientific_hash(resolved_config) != contract["scientific_config_sha256"]:
        raise ValueError(f"{task_id}: serialized config differs from the frozen scientific contract")
    receipt = json.loads(receipt_path.read_text())
    for field in (
        "step",
        "dataset_version",
        "manifest_sha256",
        "parser_identity_sha256",
        "frame_ids",
        "metric_protocol",
        "scientific_config_sha256",
    ):
        if receipt.get(field) != contract[field]:
            raise ValueError(f"{task_id}: receipt {field} does not match the frozen contract")
    if receipt.get("protocol_id") != plan["experiment_id"] or receipt.get("protocol_task_id") != task_id:
        raise ValueError(f"{task_id}: receipt task identity mismatch")
    metrics = receipt.get("metrics", {})
    for metric in contract["required_metrics"]:
        if not _finite_number(metrics.get(metric)):
            raise ValueError(f"{task_id}: missing/non-finite metric {metric}")
    signature = _validate_execution(receipt, common_signature)
    _validate_per_frame(receipt_path, contract, metrics)
    return {metric: float(metrics[metric]) for metric in contract["required_metrics"]}, signature


def validate_results(index_path: Path) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Validate all receipts and return task metrics plus their contracts."""
    plan = load_plan()
    contracts = expected_contracts()
    index = json.loads(index_path.read_text())
    if index.get("protocol_id") != plan["experiment_id"]:
        raise ValueError("run index protocol_id mismatch")
    entries = index.get("runs")
    if not isinstance(entries, list):
        raise ValueError("run index must contain a runs list")
    mapped = {entry["task_id"]: entry for entry in entries}
    if len(mapped) != len(entries) or set(mapped) != set(contracts):
        missing = sorted(set(contracts) - set(mapped))
        extra = sorted(set(mapped) - set(contracts))
        raise ValueError(f"run index is not the complete 270-task matrix; missing={missing[:3]}, extra={extra[:3]}")

    metrics_by_task: dict[str, dict[str, float]] = {}
    common_signature = None
    for task_id, contract in contracts.items():
        receipt_path = Path(mapped[task_id]["receipt"])
        if not receipt_path.is_absolute():
            receipt_path = index_path.parent / receipt_path
        metrics, signature = validate_single_result(task_id, receipt_path, contract, common_signature)
        common_signature = common_signature or signature
        metrics_by_task[task_id] = metrics
    return metrics_by_task, contracts


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values)


def _paper_label(table: str, variant: str) -> str:
    return PAPER_LABELS[table].get(variant, variant)


def _structural_metrics_by_variant(metrics_by_task, contracts, plan):
    result = {}
    for table, order in plan["structural"]["table_order"].items():
        for dataset, sweeps in plan["structural"]["datasets"].items():
            for sweep in sweeps:
                for variant in order:
                    consumer = "joint" if table == "joint" else f"{table}:{variant}"
                    matches = [
                        task_id
                        for task_id, contract in contracts.items()
                        if contract["family"] == "structural"
                        and contract["dataset"] == dataset
                        and contract["sweep"] == sweep
                        and consumer in contract["consumers"]
                        and (table != "joint" or contract["variant"] == variant)
                    ]
                    if len(matches) != 1:
                        raise ValueError(f"{table}/{dataset}/{sweep}/{variant}: expected one structural source")
                    result[table, dataset, sweep, variant] = metrics_by_task[matches[0]]
    return result


def export_paper_sources(
    output: Path, metrics_by_task: dict[str, dict[str, float]], contracts: dict[str, dict[str, Any]]
) -> None:
    """Write complete raw, structural-table and sensitivity figure sources."""
    plan = load_plan()
    required_metrics = plan["metrics"]
    dataset_labels = {"synthetic_liver": "Liver", "tus_rec_2024_qc": "Arm"}
    raw = []
    for task_id, contract in contracts.items():
        population = metrics_by_task[task_id]["num_gaussians"]
        raw.append(
            {
                "task_id": task_id,
                "family": contract["family"],
                "dataset": dataset_labels[contract["dataset"]],
                "sweep": contract["sweep"],
                "variant": contract["variant"],
                **metrics_by_task[task_id],
                "num_gaussians_k": population / 1000.0,
            }
        )
    _write_tsv(output / "all-runs.tsv", raw)

    table_consumers = {"joint": "joint", "afgm": "afgm:", "plgr": "plgr:", "cgas": "cgas:"}
    for table, consumer_prefix in table_consumers.items():
        rows = []
        for dataset in plan["structural"]["datasets"]:
            for variant in plan["structural"]["table_order"][table]:
                consumer = "joint" if table == "joint" else consumer_prefix + variant
                task_ids = [
                    task_id
                    for task_id, contract in contracts.items()
                    if contract["family"] == "structural"
                    and contract["dataset"] == dataset
                    and consumer in contract["consumers"]
                    and (table != "joint" or contract["variant"] == variant)
                ]
                if len(task_ids) != 6:
                    raise ValueError(f"{table}/{dataset}/{variant}: expected six equal-weight sweeps")
                row: dict[str, Any] = {
                    "dataset": dataset_labels[dataset],
                    "variant": _paper_label(table, variant),
                    "protocol_variant": variant,
                    "n_sweeps": len(task_ids),
                }
                for metric in required_metrics:
                    mean, sample_sd = _aggregate([metrics_by_task[task_id][metric] for task_id in task_ids])
                    row[f"{metric}_mean"] = mean
                    row[f"{metric}_sample_sd"] = sample_sd
                    if metric == "num_gaussians":
                        row["num_gaussians_k_mean"] = mean / 1000.0
                        row["num_gaussians_k_sample_sd"] = sample_sd / 1000.0
                rows.append(row)
        _write_tsv(output / f"structural-{table}.tsv", rows)

    structural = _structural_metrics_by_variant(metrics_by_task, contracts, plan)
    contrast_rows = []
    for table, contrasts in STRUCTURAL_CONTRASTS.items():
        for dataset, sweeps in plan["structural"]["datasets"].items():
            for component, before, after in contrasts:
                for metric in required_metrics:
                    before_values = [structural[table, dataset, sweep, before][metric] for sweep in sweeps]
                    after_values = [structural[table, dataset, sweep, after][metric] for sweep in sweeps]
                    deltas = [new - old for old, new in zip(before_values, after_values)]
                    direction, sign = METRIC_DIRECTIONS[metric]
                    favorable = [delta * sign for delta in deltas]
                    tolerance = 1e-6
                    contrast_rows.append(
                        {
                            "table": table,
                            "component": component,
                            "dataset": dataset_labels[dataset],
                            "before_variant": _paper_label(table, before),
                            "after_variant": _paper_label(table, after),
                            "before_protocol_variant": before,
                            "after_protocol_variant": after,
                            "n_sweeps": len(sweeps),
                            "metric": metric,
                            "direction": direction,
                            "before_mean": statistics.fmean(before_values),
                            "after_mean": statistics.fmean(after_values),
                            "mean_delta_after_minus_before": statistics.fmean(deltas),
                            "sample_sd_delta": statistics.stdev(deltas),
                            "after_better": sum(value > tolerance for value in favorable),
                            "ties": sum(abs(value) <= tolerance for value in favorable),
                            "after_worse": sum(value < -tolerance for value in favorable),
                        }
                    )
    _write_tsv(output / "structural-contrasts.tsv", contrast_rows)

    representatives = plan["sensitivity"]["representatives"]
    full = {
        (dataset, sweep): task_id
        for task_id, contract in contracts.items()
        if contract["family"] == "structural" and contract["variant"] == "A1P1C1"
        for dataset, sweep in [(contract["dataset"], contract["sweep"])]
        if representatives.get(dataset) == sweep
    }
    sensitivity_rows = []

    def add_row(panel, dataset, task_id, *, x_name, x, y_name="", y="", is_default=False):
        anchor = metrics_by_task[full[(dataset, representatives[dataset])]]
        values = metrics_by_task[task_id]
        sensitivity_rows.append(
            {
                "panel": panel,
                "dataset": dataset_labels[dataset],
                "sweep": representatives[dataset],
                "task_id": task_id,
                "x_name": x_name,
                "x": x,
                "y_name": y_name,
                "y": y,
                "is_default": int(is_default),
                **values,
                "num_gaussians_k": values["num_gaussians"] / 1000.0,
                **{f"delta_{metric}": values[metric] - anchor[metric] for metric in required_metrics},
                "delta_num_gaussians_k": (values["num_gaussians"] - anchor["num_gaussians"]) / 1000.0,
            }
        )

    for dataset, sweep in representatives.items():
        default_id = full[(dataset, sweep)]
        add_row("afgm_rho", dataset, default_id, x_name="rho", x=plan["defaults"]["rho"], is_default=True)
        for parameter in plan["sensitivity"]["plgr"]:
            add_row(
                f"plgr_{parameter}",
                dataset,
                default_id,
                x_name=parameter,
                x=plan["defaults"][parameter],
                is_default=True,
            )
        add_row(
            "cgas_qd_x_B",
            dataset,
            default_id,
            x_name="qd",
            x=plan["defaults"]["qd"],
            y_name="B",
            y=plan["defaults"]["B"],
            is_default=True,
        )
        add_row(
            "cgas_qp_x_qA",
            dataset,
            default_id,
            x_name="qp",
            x=plan["defaults"]["qp"],
            y_name="qA",
            y=plan["defaults"]["qA"],
            is_default=True,
        )
        add_row(
            "cgas_tau_alpha",
            dataset,
            default_id,
            x_name="tau_alpha",
            x=plan["defaults"]["tau_alpha"],
            is_default=True,
        )
    for task_id, contract in contracts.items():
        dataset, settings = contract["dataset"], contract["settings"]
        if contract["family"] == "sensitivity_afgm":
            add_row("afgm_rho", dataset, task_id, x_name="rho", x=settings["rho"])
        elif contract["family"] == "sensitivity_plgr":
            parameter = settings["sensitivity_parameter"]
            add_row(
                f"plgr_{parameter}",
                dataset,
                task_id,
                x_name=parameter,
                x=settings["sensitivity_value"],
            )
        elif contract["family"] == "sensitivity_cgas":
            if "qd" in settings:
                add_row(
                    "cgas_qd_x_B",
                    dataset,
                    task_id,
                    x_name="qd",
                    x=settings["qd"],
                    y_name="B",
                    y=settings["B"],
                )
            elif "qp" in settings:
                add_row(
                    "cgas_qp_x_qA",
                    dataset,
                    task_id,
                    x_name="qp",
                    x=settings["qp"],
                    y_name="qA",
                    y=settings["qA"],
                )
            else:
                add_row("cgas_tau_alpha", dataset, task_id, x_name="tau_alpha", x=settings["tau_alpha"])
    _write_tsv(output / "sensitivity.tsv", sensitivity_rows)
    (output / "acceptance.json").write_text(
        json.dumps(
            {
                "status": "accepted_complete",
                "protocol_id": plan["experiment_id"],
                "run_count": len(metrics_by_task),
                "aggregation": "equal-sweep arithmetic mean and sample SD (ddof=1); not seed uncertainty",
                "source_files": sorted(path.name for path in output.glob("*.tsv")),
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True, help="JSON run index with task_id/receipt entries")
    parser.add_argument("--output", type=Path, required=True, help="empty/new destination for accepted TSV sources")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"refusing to mix accepted sources into nonempty directory: {args.output}")
    metrics, contracts = validate_results(args.index)
    export_paper_sources(args.output, metrics, contracts)
    print(json.dumps({"status": "accepted_complete", "runs": len(metrics), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

"""Four-GPU, two-process-per-GPU scheduler for the frozen ablation matrix.

The default invocation is a read-only plan.  Training requires both ``--execute``
and an exact protocol authorization string.  The parent owns all physical GPU
locks; children never acquire or bypass them.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from nerfstudio.configs.ultrasound_ablation_protocol import (
    all_tasks,
    audit_data_contracts,
    audit_plan,
    config_for_task,
    load_plan,
)
from nerfstudio.scripts.ultrasound_ablation_results import (
    expected_contracts,
    export_paper_sources,
    validate_results,
    validate_single_result,
)
from nerfstudio.scripts.ultrasound_resources import multi_gpu_resources
from nerfstudio.utils.ultrasound_provenance import execution_identity

WORKSPACE = Path("/home/yibo/paper1")
DEFAULT_OUTPUT = WORKSPACE / "outputs/production/add-ablation-native-afgm-v1"
MINIMUM_START_FREE_BYTES = 80 * 2**30
MINIMUM_CONTINUE_FREE_BYTES = 40 * 2**30


def parse_gpus(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("GPUs must be comma-separated physical indices") from error
    if len(result) != 4 or len(set(result)) != 4 or any(index < 0 for index in result):
        raise argparse.ArgumentTypeError("Exactly four unique physical GPU indices are required")
    return result


def _task_lookup():
    return {task.task_id: task for task in all_tasks()}


def scheduled_tasks():
    """Put a representative, deliberately demanding eight-task wave first."""
    tasks = _task_lookup()
    representative = {
        "synthetic_liver": "l1",
        "tus_rec_2024_qc": "010_LH_Per_L_DtP_qc_0005_0370",
    }

    def find(family, dataset, variant):
        sweep = representative[dataset]
        return next(
            task
            for task in tasks.values()
            if task.family == family and task.dataset == dataset and task.sweep == sweep and task.variant == variant
        )

    first_wave = []
    for dataset in representative:
        first_wave += [
            find("structural", dataset, "A1P1C1"),
            find("structural", dataset, "A0P1C1"),
            find("sensitivity_plgr", dataset, "half_window_mm=4"),
            find("sensitivity_cgas", dataset, "qd=0.96,B=0.001"),
        ]
    selected = {task.task_id for task in first_wave}
    remainder = [task for task in all_tasks() if task.task_id not in selected]
    return first_wave + remainder


def _freeze_signature(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "python": identity["python"],
        "torch": identity["torch"],
        "torch_path": identity["torch_path"],
        "cuda_runtime": identity["cuda_runtime"],
        "packages": identity["packages"],
        "sources": identity["sources"],
        "toolchain": identity["toolchain"],
    }


def _assert_clean_sources(identity: dict[str, Any]) -> None:
    for name in ("nerfstudio", "gsplat"):
        source = identity["sources"][name]
        if source["dirty"]:
            raise RuntimeError(f"{name} source is dirty; formal execution requires a clean frozen tree")


def plan_summary(gpus: tuple[int, ...], output: Path, allow_shared_gpus: bool = False) -> dict[str, Any]:
    audit = audit_plan()
    tasks = scheduled_tasks()
    identity = execution_identity()
    available = shutil.disk_usage(WORKSPACE / "outputs").free
    sources_clean = all(not item["dirty"] for item in identity["sources"].values())
    status = "ready" if sources_clean and available >= MINIMUM_START_FREE_BYTES else "source_not_frozen"
    if sources_clean and available < MINIMUM_START_FREE_BYTES:
        status = "insufficient_storage"
    return {
        "status": status,
        "training_started": False,
        "protocol_id": audit["experiment_id"],
        "tasks": len(tasks),
        "unique_scientific_configs": audit["unique_scientific_configs"],
        "physical_gpus": list(gpus),
        "gpu_policy": "shared_if_not_full" if allow_shared_gpus else "idle_exclusive",
        "processes_per_gpu": 2,
        "concurrency": len(gpus) * 2,
        "first_wave_tasks": [task.task_id for task in tasks[: len(gpus) * 2]],
        "maximum_waves_if_synchronous": math.ceil(len(tasks) / (len(gpus) * 2)),
        "output": str(output),
        "storage": {
            "available_gib": available / 2**30,
            "minimum_start_gib": MINIMUM_START_FREE_BYTES / 2**30,
            "minimum_continue_gib": MINIMUM_CONTINUE_FREE_BYTES / 2**30,
        },
        "source_identity": _freeze_signature(identity),
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _load_index(path: Path, protocol_id: str) -> dict[str, Any]:
    if not path.exists():
        return {"protocol_id": protocol_id, "runs": []}
    value = json.loads(path.read_text())
    if value.get("protocol_id") != protocol_id or not isinstance(value.get("runs"), list):
        raise RuntimeError("Existing run index does not belong to this protocol")
    if len({item["task_id"] for item in value["runs"]}) != len(value["runs"]):
        raise RuntimeError("Existing run index contains duplicate task IDs")
    return value


def _write_status(output: Path, **fields) -> None:
    _atomic_json(output / "scheduler-status.json", {"updated_unix": time.time(), **fields})


def _assert_free_disk(output: Path, minimum: int) -> None:
    root = output if output.exists() else WORKSPACE / "outputs"
    available = shutil.disk_usage(root).free
    if available < minimum:
        raise RuntimeError(f"Insufficient free disk: {available / 2**30:.1f} GiB; require {minimum / 2**30:.1f} GiB")


def _worker(task_id: str, output: Path, completion: Path) -> None:
    import torch  # noqa: PLC0415 - worker CUDA visibility is fixed before interpreter launch

    from nerfstudio.scripts.train import _set_random_seed  # noqa: PLC0415 - worker-only training dependency

    plan = load_plan()
    task = _task_lookup()[task_id]
    _set_random_seed(plan["seed"])
    config = config_for_task(task, output)
    run_directory = config.get_base_dir()
    config.save_config()
    trainer = config.setup()
    trainer.setup()
    trainer.train()
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    receipt = run_directory / "evaluation" / f"step-{plan['iterations'] - 1}" / "receipt.json"
    contract = expected_contracts()[task_id]
    validate_single_result(task_id, receipt, contract)
    try:
        relative_receipt = receipt.relative_to(output)
    except ValueError:
        relative_receipt = receipt
    _atomic_json(
        completion,
        {
            "task_id": task_id,
            "receipt": str(relative_receipt),
            "run_directory": str(run_directory),
            "scientific_config_sha256": contract["scientific_config_sha256"],
            "physical_gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]),
            "accepted": True,
        },
    )


def _completion_path(output: Path, task_id: str) -> Path:
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:16]
    return output / "_scheduler/completions" / f"{digest}.json"


def _terminate_with_parent() -> None:
    """Prevent orphaned workers from outliving the process that owns GPU locks."""
    libc = ctypes.CDLL("libc.so.6")
    if libc.prctl(1, signal.SIGTERM) != 0:  # PR_SET_PDEATHSIG
        raise OSError("prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGTERM)


def _launch(task, gpu: int, output: Path):
    completion = _completion_path(output, task.task_id)
    if completion.exists():
        completion.unlink()
    log_path = output / "_scheduler/logs" / f"{task.task_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open("w")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    command = [
        sys.executable,
        "-P",
        "-m",
        "nerfstudio.scripts.ultrasound_ablation_batch",
        "--worker-task",
        task.task_id,
        "--output",
        str(output),
        "--completion",
        str(completion),
    ]
    try:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            preexec_fn=_terminate_with_parent,  # noqa: PLW1509 - scheduler is deliberately single-threaded
        )
    except BaseException:
        stream.close()
        raise
    return {"process": process, "task": task, "gpu": gpu, "stream": stream, "log": log_path}


def _accept_finished(item, output: Path, index: dict[str, Any]) -> None:
    item["stream"].close()
    task_id = item["task"].task_id
    if item["process"].returncode != 0:
        raise RuntimeError(f"{task_id} failed on GPU {item['gpu']}; see {item['log']}")
    completion = _completion_path(output, task_id)
    if not completion.is_file():
        raise RuntimeError(f"{task_id} exited without an accepted completion record")
    record = json.loads(completion.read_text())
    if record.get("task_id") != task_id or record.get("accepted") is not True:
        raise RuntimeError(f"{task_id} completion record is invalid")
    index["runs"].append({"task_id": task_id, "receipt": record["receipt"]})
    _atomic_json(output / "run-index.json", index)


def _run_first_wave(tasks, slots, output, index):
    running = []
    try:
        for task, gpu in zip(tasks, slots):
            running.append(_launch(task, gpu, output))
    except BaseException:
        for item in running:
            item["process"].terminate()
            item["process"].wait()
            item["stream"].close()
        raise
    errors = []
    try:
        for item in running:
            item["process"].wait()
            try:
                _accept_finished(item, output, index)
            except Exception as error:  # preserve all first-wave logs before stopping
                errors.append(str(error))
    except KeyboardInterrupt:
        for item in running:
            if item["process"].poll() is None:
                item["process"].terminate()
            item["process"].wait()
            if not item["stream"].closed:
                item["stream"].close()
        raise
    if errors:
        raise RuntimeError("First-wave acceptance failed:\n" + "\n".join(errors))


def _run_dynamic(tasks, slots, output, index):
    queue = deque(tasks)
    free = list(slots)
    running = []
    failure = None
    try:
        while queue or running:
            while queue and free and failure is None:
                try:
                    _assert_free_disk(output, MINIMUM_CONTINUE_FREE_BYTES)
                    running.append(_launch(queue.popleft(), free.pop(0), output))
                except Exception as error:
                    failure = error
            if failure is not None and not running:
                break
            finished = [item for item in running if item["process"].poll() is not None]
            if not finished:
                time.sleep(1)
                continue
            for item in finished:
                running.remove(item)
                free.append(item["gpu"])
                try:
                    _accept_finished(item, output, index)
                except Exception as error:
                    failure = failure or error
            if failure is not None and running:
                for item in list(running):
                    item["process"].wait()
                    try:
                        _accept_finished(item, output, index)
                    except Exception as error:
                        failure = RuntimeError(f"{failure}\n{error}")
                    running.remove(item)
    except KeyboardInterrupt:
        for item in running:
            if item["process"].poll() is None:
                item["process"].terminate()
            item["process"].wait()
            item["stream"].close()
        raise
    if failure is not None:
        raise failure


def _finalize(output: Path, task_count: int, index: dict[str, Any]) -> None:
    metrics, contracts = validate_results(output / "run-index.json")
    paper_sources = output / "paper-sources"
    acceptance = paper_sources / "acceptance.json"
    if paper_sources.exists() and any(paper_sources.iterdir()):
        if not acceptance.is_file():
            raise RuntimeError(f"Refusing to overwrite incomplete paper sources: {paper_sources}")
        accepted = json.loads(acceptance.read_text())
        if accepted.get("status") != "accepted_complete" or accepted.get("run_count") != task_count:
            raise RuntimeError(f"Existing paper sources do not match the complete batch: {paper_sources}")
    else:
        export_paper_sources(paper_sources, metrics, contracts)
    _write_status(output, status="accepted_complete", total=task_count, accepted=len(index["runs"]), remaining=0)


def execute(gpus: tuple[int, ...], output: Path, resume: bool, allow_shared_gpus: bool = False) -> None:
    plan = load_plan()
    protocol_id = plan["experiment_id"]
    tasks = scheduled_tasks()
    identity = execution_identity()
    _assert_clean_sources(identity)
    _assert_free_disk(output, MINIMUM_START_FREE_BYTES)
    data_audit = audit_data_contracts()
    freeze = {
        "protocol_id": protocol_id,
        "execution": _freeze_signature(identity),
        "gpus": list(gpus),
        "processes_per_gpu": 2,
        "gpu_policy": "shared_if_not_full" if allow_shared_gpus else "idle_exclusive",
        "data_audit": data_audit,
    }
    freeze_path = output / "freeze.json"
    if output.exists() and any(output.iterdir()) and not resume:
        raise RuntimeError(f"Output is nonempty; use --resume only for this exact frozen batch: {output}")
    if resume and not freeze_path.is_file():
        raise RuntimeError("--resume target has no frozen batch identity")
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise RuntimeError("Current source/runtime/GPU allocation differs from the frozen batch")
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(freeze_path, freeze)
    index = _load_index(output / "run-index.json", protocol_id)
    existing = {item["task_id"] for item in index["runs"]}
    unknown = existing - {task.task_id for task in tasks}
    if unknown:
        raise RuntimeError(f"Run index contains unknown tasks: {sorted(unknown)[:3]}")
    contracts = expected_contracts()
    common_signature = None
    for entry in index["runs"]:
        receipt = Path(entry["receipt"])
        if not receipt.is_absolute():
            receipt = output / receipt
        _, signature = validate_single_result(entry["task_id"], receipt, contracts[entry["task_id"]], common_signature)
        common_signature = common_signature or signature
    remaining = [task for task in tasks if task.task_id not in existing]
    if not remaining:
        _finalize(output, len(tasks), index)
        return
    slots = [gpu for gpu in gpus for _ in range(2)]
    _write_status(
        output,
        status="starting",
        total=len(tasks),
        accepted=len(existing),
        remaining=len(remaining),
        gpus=list(gpus),
        processes_per_gpu=2,
    )
    try:
        with multi_gpu_resources(gpus, require_idle=not allow_shared_gpus) as devices:
            _atomic_json(output / "gpu-lease.json", devices)
            gate_ids = {task.task_id for task in tasks[: len(slots)]}
            gate_remaining = [task for task in tasks[: len(slots)] if task.task_id not in existing]
            if gate_remaining:
                _write_status(
                    output,
                    status="first_wave",
                    total=len(tasks),
                    accepted=len(index["runs"]),
                    running=len(gate_remaining),
                )
                _run_first_wave(gate_remaining, slots, output, index)
                existing = {item["task_id"] for item in index["runs"]}
                if not gate_ids.issubset(existing):
                    raise RuntimeError("The complete eight-task acceptance gate has not passed")
                remaining = [task for task in tasks if task.task_id not in existing]
            _write_status(
                output,
                status="running",
                total=len(tasks),
                accepted=len(index["runs"]),
                remaining=len(remaining),
            )
            _run_dynamic(remaining, slots, output, index)
        _finalize(output, len(tasks), index)
    except BaseException as error:
        _write_status(
            output,
            status="failed_closed",
            total=len(tasks),
            accepted=len(index["runs"]),
            remaining=len(tasks) - len(index["runs"]),
            error=str(error),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("4,5,6,7"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorization")
    parser.add_argument(
        "--allow-shared-gpus",
        action="store_true",
        help="permit lightweight unlocked jobs on selected GPUs; paper1 ownership locks are still required",
    )
    parser.add_argument("--worker-task", help=argparse.SUPPRESS)
    parser.add_argument("--completion", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_task:
        if args.completion is None:
            parser.error("worker requires --completion")
        _worker(args.worker_task, args.output.resolve(), args.completion.resolve())
        return
    summary = plan_summary(args.gpus, args.output.resolve(), args.allow_shared_gpus)
    print(json.dumps(summary, indent=2), flush=True)
    if not args.execute:
        return
    protocol_id = load_plan()["experiment_id"]
    if args.authorization != protocol_id:
        parser.error(f"formal execution requires --authorization {protocol_id}")
    if args.resume and not args.output.exists():
        parser.error("--resume requires an existing batch output")
    execute(args.gpus, args.output.resolve(), args.resume, args.allow_shared_gpus)


if __name__ == "__main__":
    main()

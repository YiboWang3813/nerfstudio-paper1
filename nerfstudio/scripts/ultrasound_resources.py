"""Cooperate with shared-runtime installers and physical GPU users."""

import fcntl
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path


def _gpu_rows():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    result = {}
    for row in rows.splitlines():
        index, uuid, name, total, used, utilization = (value.strip() for value in row.split(","))
        result[int(index)] = {
            "index": int(index),
            "uuid": uuid,
            "name": name,
            "memory_total_mib": int(total),
            "memory_used_mib": int(used),
            "utilization_percent": int(utilization),
        }
    return result


@contextmanager
def multi_gpu_resources(gpus, *, require_idle: bool = True):
    """Hold one shared environment lease and exclusive locks for all requested physical GPUs.

    ``require_idle=False`` permits coexistence with lightweight, unlocked jobs,
    while still preventing another paper1 scheduler from claiming the same cards.
    """
    requested = tuple(sorted(int(gpu) for gpu in gpus))
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Physical GPU indices must be a nonempty unique list.")
    with open("/home/yibo/shared/envs/.provision.lock", "a") as environment:
        fcntl.flock(environment, fcntl.LOCK_SH)
        available = _gpu_rows()
        missing = sorted(set(requested) - set(available))
        if missing:
            raise ValueError(f"Unknown physical GPU indices: {missing}")
        locks = Path("/home/yibo/shared/cache/locks")
        locks.mkdir(parents=True, exist_ok=True)
        handles = []
        try:
            for index in requested:
                handle = (locks / f"gpu-{index}.lock").open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    handle.close()
                    raise RuntimeError(f"Physical GPU {index} is already locked.") from error
                handles.append(handle)
            current = _gpu_rows()
            if require_idle:
                busy = [
                    index
                    for index in requested
                    if current[index]["memory_used_mib"] > 256 or current[index]["utilization_percent"] > 5
                ]
                if busy:
                    raise RuntimeError(f"Requested physical GPUs are not idle: {busy}")
            else:
                # Two paper1 workers peak well below this headroom in the bounded
                # probe; refuse genuinely full cards even in shared mode.
                insufficient = [
                    index
                    for index in requested
                    if current[index]["memory_total_mib"] - current[index]["memory_used_mib"] < 4096
                ]
                if insufficient:
                    raise RuntimeError(f"Requested physical GPUs lack 4096 MiB free headroom: {insufficient}")
            yield {index: current[index] for index in requested}
        finally:
            for handle in reversed(handles):
                handle.close()


@contextmanager
def resources(gpu=False):
    with open("/home/yibo/shared/envs/.provision.lock", "a") as environment:
        fcntl.flock(environment, fcntl.LOCK_SH)
        if not gpu:
            yield
            return
        requested = os.environ.get("CUDA_VISIBLE_DEVICES")
        if requested is not None and not requested.isdecimal():
            raise ValueError("Select one physical GPU number with CUDA_VISIBLE_DEVICES.")
        rows = _gpu_rows()
        locks = Path("/home/yibo/shared/cache/locks")
        locks.mkdir(parents=True, exist_ok=True)
        for index, row in rows.items():
            if requested is not None and index != int(requested):
                continue
            if row["memory_used_mib"] > 256 or row["utilization_percent"] > 5:
                continue
            handle = (locks / f"gpu-{index}.lock").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                current = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=" + str(index),
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                memory, utilization = map(int, current.strip().split(","))
                if memory > 256 or utilization > 5:
                    continue
                os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
                yield
            finally:
                handle.close()
            return
        raise RuntimeError("No requested idle GPU is available; existing GPU jobs were left untouched.")

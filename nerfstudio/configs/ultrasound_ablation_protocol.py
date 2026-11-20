"""Executable, non-training protocol for the unified AFGM ablation matrix.

The matrix deliberately rebuilds every paper-facing result with the current
native implementation.  Historical outputs are evidence only and are not mixed
with these runs.  Importing or auditing this module never starts training.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from nerfstudio.configs.ultrasound_protocol import production_config

REPOSITORY = Path(__file__).resolve().parents[2]
PLAN_PATH = REPOSITORY / "experiments/paper1/matrices/add_ablation.json"
DATA_ROOT = Path("/home/yibo/shared/datasets")


@dataclass(frozen=True)
class AblationTask:
    task_id: str
    family: str
    dataset: str
    sweep: str
    variant: str
    consumers: tuple[str, ...]
    settings: tuple[tuple[str, Any], ...]

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.settings)


def load_plan() -> dict[str, Any]:
    return json.loads(PLAN_PATH.read_text())


def _task(family, dataset, sweep, variant, consumers, **settings) -> AblationTask:
    clean = variant.lower().replace(" ", "_").replace("+", "_plus_").replace("/", "_").replace(".", "p")
    return AblationTask(
        task_id=f"{family}__{dataset}__{sweep}__{clean}",
        family=family,
        dataset=dataset,
        sweep=sweep,
        variant=variant,
        consumers=tuple(consumers),
        settings=tuple(sorted(settings.items())),
    )


def structural_tasks(plan: dict[str, Any] | None = None) -> list[AblationTask]:
    plan = plan or load_plan()
    tasks = []
    joint_order = plan["structural"]["table_order"]["joint"]
    for dataset, sweeps in plan["structural"]["datasets"].items():
        for sweep in sweeps:
            for label in joint_order:
                afgm, plgr, cgas = int(label[1]), int(label[3]), int(label[5])
                consumers = ["joint"]
                if label == "A0P1C1":
                    consumers.append("afgm:MP")
                if label == "A1P0C1":
                    consumers.append("plgr:Plane")
                if label == "A1P1C0":
                    consumers.append("cgas:GD")
                if label == "A1P1C1":
                    consumers += [
                        "afgm:AFGM",
                        "plgr:Fixed+Full",
                        "cgas:Full CGAS",
                        "sensitivity:default",
                    ]
                tasks.append(
                    _task(
                        "structural",
                        dataset,
                        sweep,
                        label,
                        consumers,
                        pose="canonical" if afgm else "file",
                        spacing_mode="uniform",
                        rho=1.0,
                        local="fixed" if plgr else "none",
                        global_mode="integral" if plgr else "none",
                        densification="residual_guided" if cgas else "gradient",
                        pruning=("path_aware" if plgr else "local_aware") if cgas else "opacity",
                    )
                )
            tasks += [
                _task(
                    "structural",
                    dataset,
                    sweep,
                    "MG-S",
                    ["afgm:MG-S"],
                    pose="canonical",
                    spacing_mode="file_step_norm",
                    rho=1.0,
                    local="fixed",
                    global_mode="integral",
                    densification="residual_guided",
                    pruning="path_aware",
                ),
                _task(
                    "structural",
                    dataset,
                    sweep,
                    "MG-A",
                    ["afgm:MG-A"],
                    pose="canonical",
                    spacing_mode="file_axis_projection",
                    rho=1.0,
                    local="fixed",
                    global_mode="integral",
                    densification="residual_guided",
                    pruning="path_aware",
                ),
            ]
            for label, local, global_mode in (
                ("Fixed", "fixed", "none"),
                ("Adaptive", "adaptive", "none"),
                ("Fixed+Simple", "fixed", "slice_depth"),
            ):
                tasks.append(
                    _task(
                        "structural",
                        dataset,
                        sweep,
                        label,
                        [f"plgr:{label}"],
                        pose="canonical",
                        spacing_mode="uniform",
                        rho=1.0,
                        local=local,
                        global_mode=global_mode,
                        densification="residual_guided",
                        pruning="local_aware" if global_mode == "none" else "path_aware",
                    )
                )
            for label, pruning in (("RGD", "none"), ("RGD+OP", "opacity"), ("RGD+LP", "local_aware")):
                tasks.append(
                    _task(
                        "structural",
                        dataset,
                        sweep,
                        label,
                        [f"cgas:{label}"],
                        pose="canonical",
                        spacing_mode="uniform",
                        rho=1.0,
                        local="fixed",
                        global_mode="integral",
                        densification="residual_guided",
                        pruning=pruning,
                    )
                )
    return tasks


def sensitivity_tasks(plan: dict[str, Any] | None = None) -> list[AblationTask]:
    plan = plan or load_plan()
    defaults, sensitivity = plan["defaults"], plan["sensitivity"]
    tasks = []
    for dataset, sweep in sensitivity["representatives"].items():
        common = dict(
            pose="canonical",
            spacing_mode="uniform",
            rho=1.0,
            local="fixed",
            global_mode="integral",
            densification="residual_guided",
            pruning="path_aware",
        )
        for value in sensitivity["afgm_rho"]:
            if value != defaults["rho"]:
                tasks.append(
                    _task(
                        "sensitivity_afgm",
                        dataset,
                        sweep,
                        f"rho={value:g}",
                        ["sensitivity:afgm_rho"],
                        **dict(common, rho=value),
                    )
                )
        for parameter, values in sensitivity["plgr"].items():
            default = defaults[parameter]
            for value in values:
                if value != default:
                    tasks.append(
                        _task(
                            "sensitivity_plgr",
                            dataset,
                            sweep,
                            f"{parameter}={value:g}",
                            [f"sensitivity:plgr:{parameter}"],
                            **dict(common, sensitivity_parameter=parameter, sensitivity_value=value),
                        )
                    )
        cgas = sensitivity["cgas"]
        for qd, budget in itertools.product(cgas["qd"], cgas["B"]):
            if (qd, budget) != (defaults["qd"], defaults["B"]):
                tasks.append(
                    _task(
                        "sensitivity_cgas",
                        dataset,
                        sweep,
                        f"qd={qd:g},B={budget:g}",
                        ["sensitivity:cgas:qd_x_B"],
                        **dict(common, qd=qd, B=budget),
                    )
                )
        for qp, qa in itertools.product(cgas["qp"], cgas["qA"]):
            if (qp, qa) != (defaults["qp"], defaults["qA"]):
                tasks.append(
                    _task(
                        "sensitivity_cgas",
                        dataset,
                        sweep,
                        f"qp={qp:g},qA={qa:g}",
                        ["sensitivity:cgas:qp_x_qA"],
                        **dict(common, qp=qp, qA=qa),
                    )
                )
        for value in cgas["tau_alpha"]:
            if value != defaults["tau_alpha"]:
                tasks.append(
                    _task(
                        "sensitivity_cgas",
                        dataset,
                        sweep,
                        f"tau_alpha={value:g}",
                        ["sensitivity:cgas:tau_alpha"],
                        **dict(common, tau_alpha=value),
                    )
                )
    return tasks


def all_tasks(plan: dict[str, Any] | None = None) -> list[AblationTask]:
    plan = plan or load_plan()
    return structural_tasks(plan) + sensitivity_tasks(plan)


def _manifest(task: AblationTask) -> Path:
    return DATA_ROOT / task.dataset / "p100k-native-v2" / task.sweep / "manifest.json"


def _set_pose(cfg, task: AblationTask, manifest_data: dict[str, Any]) -> None:
    options = task.options
    parser = cfg.pipeline.datamanager.dataparser
    parser.pose_mode = options["pose"]
    parser.canonical_spacing_mode = options["spacing_mode"]
    parser.canonical_spacing_scale = float(options["rho"])
    parser.canonical_axis = "z"
    ids = {
        index: frame
        for split in manifest_data["splits"].values()
        for index, frame in zip(split["indices"], split["frame_ids"])
    }
    parser.canonical_reference_frame_id = ids[0]
    parser.canonical_spacing_mm = float(manifest_data["geometry"]["elevational_spacing_mm"]) * float(options["rho"])


def config_for_task(task: AblationTask, output: Path):
    manifest = _manifest(task)
    data = json.loads(manifest.read_text())
    cfg = production_config("ours", manifest, output)
    cfg.experiment_name = task.task_id
    cfg.pipeline.evaluation_output = cfg.get_base_dir() / "evaluation"
    _set_pose(cfg, task, data)
    options, renderer, density = task.options, cfg.pipeline.model.renderer, cfg.pipeline.model.density
    renderer.local_conditioning_mode = options["local"]
    renderer.ray_attenuation_enabled = options["global_mode"] != "none"
    renderer.ray_attenuation_formula = "integral" if options["global_mode"] == "none" else options["global_mode"]
    density.densification = options["densification"]
    density.pruning = options["pruning"]

    parameter = options.get("sensitivity_parameter")
    if parameter:
        value = options["sensitivity_value"]
        attribute = {
            "sigma_ele_mm": "us_focus_sigma_ele_0",
            "beta": "ray_attenuation_beta",
            "lambda_ray": "ray_attenuation_strength",
            "Nq": "ray_attenuation_quadrature_points",
            "half_window_mm": "ray_attenuation_quadrature_window_mm",
        }[parameter]
        setattr(renderer, attribute, value)
    if "qd" in options:
        density.score_quantile = options["qd"]
        density.max_fraction = options["B"]
    if "qp" in options:
        density.low_contribution_quantile = options["qp"]
        density.path_contribution_quantile = options["qA"]
    if "tau_alpha" in options:
        density.prune_echo_alpha = options["tau_alpha"]
    renderer.__post_init__()
    cfg.pipeline.protocol_id = load_plan()["experiment_id"]
    cfg.pipeline.protocol_task_id = task.task_id
    cfg.pipeline.scientific_config_sha256 = scientific_hash(cfg)
    return cfg


def _plain(value):
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items() if key != "_target"}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def scientific_identity(cfg) -> dict[str, Any]:
    parser = cfg.pipeline.datamanager.dataparser
    manifest = Path(parser.data)
    return {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": cfg.machine.seed,
        "datamanager_seed": cfg.pipeline.datamanager.seed,
        "iterations": cfg.max_num_iterations,
        "final_evaluation_step": cfg.steps_per_eval_all_images,
        "trainer": {
            "machine": _plain(cfg.machine),
            "steps_per_save": cfg.steps_per_save,
            "steps_per_eval_batch": cfg.steps_per_eval_batch,
            "steps_per_eval_image": cfg.steps_per_eval_image,
            "steps_per_eval_all_images": cfg.steps_per_eval_all_images,
            "mixed_precision": cfg.mixed_precision,
            "use_grad_scaler": cfg.use_grad_scaler,
            "save_only_latest_checkpoint": cfg.save_only_latest_checkpoint,
            "gradient_accumulation_steps": _plain(cfg.gradient_accumulation_steps),
            "load_dir": _plain(cfg.load_dir),
            "load_step": cfg.load_step,
            "load_checkpoint": _plain(cfg.load_checkpoint),
        },
        "dataparser": _plain(parser),
        "sampler": {
            "num_gaussians": cfg.pipeline.model.num_gaussians,
            "uniform_ratio": cfg.pipeline.uniform_ratio,
            "intensity_threshold": cfg.pipeline.intensity_threshold,
            "jitter_radius_mm": cfg.pipeline.jitter_radius_mm,
            "initial_scales_mm": list(cfg.pipeline.initial_scales_mm),
            "initial_quats_wxyz": list(cfg.pipeline.initial_quats_wxyz),
        },
        "model": _plain(cfg.pipeline.model),
        "optimizers": _plain(cfg.optimizers),
    }


def scientific_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(scientific_identity(cfg), sort_keys=True).encode()).hexdigest()


def _without_pose(identity: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(identity))
    parser = result["dataparser"]
    for key in (
        "pose_mode",
        "canonical_spacing_mm",
        "canonical_spacing_mode",
        "canonical_spacing_scale",
        "canonical_axis",
        "canonical_reference_frame_id",
    ):
        parser.pop(key, None)
    return result


def audit_plan(tasks: Iterable[AblationTask] | None = None) -> dict[str, Any]:
    plan = load_plan()
    tasks = list(tasks or all_tasks(plan))
    expected = plan["expected_unique_runs"]
    counts = Counter(task.family for task in tasks)
    assert counts == {
        "structural": expected["structural"],
        "sensitivity_afgm": expected["afgm_sensitivity_nondefault"],
        "sensitivity_plgr": expected["plgr_sensitivity_nondefault"],
        "sensitivity_cgas": expected["cgas_sensitivity_nondefault"],
    }
    assert len(tasks) == expected["total"] == len({task.task_id for task in tasks})
    by_case = defaultdict(list)
    hashes = {}
    configs = {}
    for task in tasks:
        manifest = _manifest(task)
        assert manifest.is_file(), manifest
        cfg = config_for_task(task, Path("/tmp/add-ablation-audit"))
        configs[task.task_id] = cfg
        identity = scientific_identity(cfg)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        assert digest not in hashes, (task.task_id, hashes.get(digest))
        hashes[digest] = task.task_id
        assert cfg.machine.seed == cfg.pipeline.datamanager.seed == plan["seed"]
        assert cfg.machine.num_devices == cfg.machine.num_machines == 1
        assert cfg.machine.device_type == "cuda"
        assert cfg.max_num_iterations == plan["iterations"]
        assert cfg.steps_per_save == plan["iterations"]
        assert cfg.steps_per_eval_batch == cfg.steps_per_eval_image == 0
        assert cfg.steps_per_eval_all_images == plan["iterations"] - 1
        assert cfg.save_only_latest_checkpoint
        assert not cfg.mixed_precision and not cfg.use_grad_scaler
        assert not cfg.gradient_accumulation_steps
        assert cfg.load_dir is cfg.load_step is cfg.load_checkpoint is None
        assert cfg.pipeline.model.num_gaussians == plan["initial_gaussians"]
        assert cfg.pipeline.model.full_metrics
        assert cfg.pipeline.intensity_threshold == (0.05 if task.dataset == "synthetic_liver" else 0.03)
        defaults, options = plan["defaults"], task.options
        renderer, density = cfg.pipeline.model.renderer, cfg.pipeline.model.density
        renderer_fields = {
            "sigma_ele_mm": "us_focus_sigma_ele_0",
            "beta": "ray_attenuation_beta",
            "lambda_ray": "ray_attenuation_strength",
            "Nq": "ray_attenuation_quadrature_points",
            "half_window_mm": "ray_attenuation_quadrature_window_mm",
        }
        varied = options.get("sensitivity_parameter")
        for parameter, attribute in renderer_fields.items():
            expected_value = options["sensitivity_value"] if varied == parameter else defaults[parameter]
            assert getattr(renderer, attribute) == expected_value, (task.task_id, attribute)
        for parameter, attribute in {
            "qd": "score_quantile",
            "B": "max_fraction",
            "qp": "low_contribution_quantile",
            "qA": "path_contribution_quantile",
            "tau_alpha": "prune_echo_alpha",
        }.items():
            assert getattr(density, attribute) == options.get(parameter, defaults[parameter]), (
                task.task_id,
                attribute,
            )
        if task.family != "structural" or not task.variant.startswith("A0"):
            if task.variant != "MP":
                assert task.options["pose"] == "canonical"
        by_case[task.dataset, task.sweep].append(task)

    structural_cases = {
        (dataset, sweep) for dataset, sweeps in plan["structural"]["datasets"].items() for sweep in sweeps
    }
    for case in structural_cases:
        subset = [task for task in by_case[case] if task.family == "structural"]
        assert len(subset) == plan["structural"]["unique_variants_per_sweep"]
        mp = next(task for task in subset if task.variant == "A0P1C1")
        afgm = next(task for task in subset if task.variant == "A1P1C1")
        assert _without_pose(scientific_identity(configs[mp.task_id])) == _without_pose(
            scientific_identity(configs[afgm.task_id])
        )

    expected_consumers = {
        "joint": 8 * 12,
        "afgm:MP": 12,
        "afgm:MG-S": 12,
        "afgm:MG-A": 12,
        "afgm:AFGM": 12,
        "plgr:Plane": 12,
        "plgr:Fixed": 12,
        "plgr:Adaptive": 12,
        "plgr:Fixed+Simple": 12,
        "plgr:Fixed+Full": 12,
        "cgas:GD": 12,
        "cgas:RGD": 12,
        "cgas:RGD+OP": 12,
        "cgas:RGD+LP": 12,
        "cgas:Full CGAS": 12,
    }
    consumer_counts = Counter(consumer for task in tasks for consumer in task.consumers)
    for consumer, count in expected_consumers.items():
        assert consumer_counts[consumer] == count, (consumer, consumer_counts[consumer])
    return {
        "status": "prepared_not_authorized",
        "experiment_id": plan["experiment_id"],
        "task_count": len(tasks),
        "family_counts": dict(counts),
        "structural_cases": len(structural_cases),
        "unique_scientific_configs": len(hashes),
        "historical_reuse": 0,
        "current_native_reuse": 0,
        "main_vs_afgm_only_pose_differences_verified": len(structural_cases),
        "consumer_counts": dict(sorted(consumer_counts.items())),
    }


def audit_data_contracts() -> dict[str, Any]:
    """Verify every selected payload and all four pose-parser paths before GPU work."""
    plan = load_plan()
    structural = structural_tasks(plan)
    variants = ("A0P1C1", "A1P1C1", "MG-S", "MG-A")
    checked = []
    for dataset, sweeps in plan["structural"]["datasets"].items():
        for sweep in sweeps:
            manifest = json.loads((DATA_ROOT / dataset / plan["dataset_version"] / sweep / "manifest.json").read_text())
            for index, variant in enumerate(variants):
                task = next(
                    task
                    for task in structural
                    if task.dataset == dataset and task.sweep == sweep and task.variant == variant
                )
                cfg = config_for_task(task, Path("/tmp/add-ablation-data-audit"))
                parser_config = cfg.pipeline.datamanager.dataparser
                # The first path verifies both train/test payload hashes. The other
                # pose paths reuse those exact arrays and exercise geometry only.
                parser_config.verify_hashes = index == 0
                parser = parser_config.setup()
                train = parser.get_dataparser_outputs("train")
                test = parser.get_dataparser_outputs("test")
                assert train.metadata["frame_ids"] == manifest["splits"]["train"]["frame_ids"]
                assert test.metadata["frame_ids"] == manifest["splits"]["test"]["frame_ids"]
                assert train.metadata["manifest_sha256"] == test.metadata["manifest_sha256"]
                assert train.metadata["parser_identity_sha256"] == test.metadata["parser_identity_sha256"]
                checked.append(task.task_id)
    return {
        "status": "data_contracts_verified",
        "cases": sum(len(sweeps) for sweeps in plan["structural"]["datasets"].values()),
        "payload_hash_verified_cases": sum(len(sweeps) for sweeps in plan["structural"]["datasets"].values()),
        "pose_parser_paths": len(checked),
        "variants": list(variants),
    }


if __name__ == "__main__":
    print(json.dumps(audit_plan(), indent=2))

"""Preflight contracts for the paper-facing unified ablation matrix."""

import csv
import json
from collections import Counter

import pytest
import torch

from nerfstudio.configs.ultrasound_ablation_protocol import all_tasks, audit_plan, config_for_task, scientific_hash
from nerfstudio.models.acoustic_slice import AcousticSliceModel
from nerfstudio.scripts.ultrasound_ablation_batch import parse_gpus, scheduled_tasks
from nerfstudio.scripts.ultrasound_ablation_results import (
    expected_contracts,
    export_paper_sources,
    validate_single_result,
)


def _task(tasks, *, family="structural", dataset="tus_rec_2024_qc", variant):
    return next(task for task in tasks if task.family == family and task.dataset == dataset and task.variant == variant)


def test_unified_ablation_matrix_is_complete_and_unique():
    report = audit_plan()
    assert report["task_count"] == report["unique_scientific_configs"] == 270
    assert report["family_counts"] == {
        "structural": 192,
        "sensitivity_afgm": 12,
        "sensitivity_plgr": 30,
        "sensitivity_cgas": 36,
    }
    assert report["main_vs_afgm_only_pose_differences_verified"] == 12
    assert report["historical_reuse"] == report["current_native_reuse"] == 0


def test_structural_variants_bind_to_native_fields(tmp_path):
    tasks = all_tasks()
    full = config_for_task(_task(tasks, variant="A1P1C1"), tmp_path)
    assert full.pipeline.datamanager.dataparser.pose_mode == "canonical"
    assert full.pipeline.intensity_threshold == 0.03
    assert full.pipeline.model.renderer.local_conditioning_mode == "fixed"
    assert full.pipeline.model.renderer.ray_attenuation_enabled
    assert full.pipeline.model.renderer.ray_attenuation_formula == "integral"
    assert full.pipeline.model.density.densification == "residual_guided"
    assert full.pipeline.model.density.pruning == "path_aware"
    assert full.pipeline.protocol_id == "add-ablation-native-afgm-v1"
    assert full.pipeline.protocol_task_id == "structural__tus_rec_2024_qc__010_LH_Per_C_DtP_qc_0140_0514__a1p1c1"
    assert len(full.pipeline.scientific_config_sha256) == 64
    assert full.pipeline.evaluation_output == full.get_base_dir() / "evaluation"

    plane = config_for_task(_task(tasks, variant="A1P0C1"), tmp_path)
    assert plane.pipeline.model.renderer.local_conditioning_mode == "none"
    assert not plane.pipeline.model.renderer.ray_attenuation_enabled
    assert plane.pipeline.model.density.pruning == "local_aware"

    simple = config_for_task(_task(tasks, variant="Fixed+Simple"), tmp_path)
    assert simple.pipeline.datamanager.dataparser.pose_mode == "canonical"
    assert simple.pipeline.model.renderer.local_conditioning_mode == "fixed"
    assert simple.pipeline.model.renderer.ray_attenuation_enabled
    assert simple.pipeline.model.renderer.ray_attenuation_formula == "slice_depth"

    mg_s = config_for_task(_task(tasks, variant="MG-S"), tmp_path)
    mg_a = config_for_task(_task(tasks, variant="MG-A"), tmp_path)
    assert mg_s.pipeline.datamanager.dataparser.canonical_spacing_mode == "file_step_norm"
    assert mg_a.pipeline.datamanager.dataparser.canonical_spacing_mode == "file_axis_projection"


def test_sensitivity_axes_change_only_the_named_native_fields(tmp_path):
    tasks = all_tasks()
    sigma = config_for_task(
        _task(tasks, family="sensitivity_plgr", dataset="synthetic_liver", variant="sigma_ele_mm=0.8"),
        tmp_path,
    )
    assert sigma.pipeline.model.renderer.us_focus_sigma_ele_0 == 0.8
    assert sigma.pipeline.datamanager.dataparser.pose_mode == "canonical"

    grid = config_for_task(
        _task(tasks, family="sensitivity_cgas", dataset="synthetic_liver", variant="qd=0.96,B=0.001"),
        tmp_path,
    )
    assert grid.pipeline.model.density.score_quantile == 0.96
    assert grid.pipeline.model.density.max_fraction == 0.001
    assert grid.pipeline.datamanager.dataparser.pose_mode == "canonical"

    tau = config_for_task(
        _task(tasks, family="sensitivity_cgas", dataset="synthetic_liver", variant="tau_alpha=5e-05"),
        tmp_path,
    )
    assert tau.pipeline.model.density.prune_echo_alpha == 5e-5


def test_scientific_hash_covers_trainer_execution_semantics(tmp_path):
    task = _task(all_tasks(), dataset="synthetic_liver", variant="A1P1C1")
    config = config_for_task(task, tmp_path)
    frozen = scientific_hash(config)
    config.mixed_precision = True
    assert scientific_hash(config) != frozen
    config.mixed_precision = False
    config.steps_per_save -= 1
    assert scientific_hash(config) != frozen


def test_gaussian_population_is_an_explicit_evaluation_metric():
    model = object.__new__(AcousticSliceModel)
    torch.nn.Module.__init__(model)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0))
    model.gaussians = torch.nn.ParameterDict({"means": torch.nn.Parameter(torch.zeros(7, 3))})
    values = model.get_metrics_dict({"ultrasound": torch.zeros(2, 2, 1)}, {"image": torch.zeros(2, 2, 1)})
    assert int(values["num_gaussians"]) == 7
    assert int(values["num_parameters"]) == 21


def test_result_contract_and_paper_exports_cover_the_whole_matrix(tmp_path):
    contracts = expected_contracts()
    assert len(contracts) == 270
    assert all(len(contract["scientific_config_sha256"]) == 64 for contract in contracts.values())
    assert all(contract["frame_ids"] for contract in contracts.values())
    metrics = {
        task_id: {
            "psnr": 30.0,
            "l1": 0.02,
            "ssim": 0.8,
            "lpips": 0.1,
            "dists": 0.1,
            "gmsd": 0.05,
            "num_gaussians": 500000.0,
        }
        for task_id in contracts
    }
    export_paper_sources(tmp_path, metrics, contracts)
    expected_rows = {
        "all-runs.tsv": 270,
        "structural-joint.tsv": 16,
        "structural-afgm.tsv": 8,
        "structural-plgr.tsv": 10,
        "structural-cgas.tsv": 10,
        "structural-contrasts.tsv": 322,
        "sensitivity.tsv": 96,
    }
    for filename, count in expected_rows.items():
        with (tmp_path / filename).open(newline="") as stream:
            assert len(list(csv.DictReader(stream, delimiter="\t"))) == count
    with (tmp_path / "structural-cgas.tsv").open(newline="") as stream:
        cgas = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["variant"] for row in cgas[:5]] == [
        "GD + AP",
        "RGD",
        "RGD + AP",
        "RGD + LP",
        "Full CGAS",
    ]
    assert all(float(row["num_gaussians_k_mean"]) == 500.0 for row in cgas)
    with (tmp_path / "structural-contrasts.tsv").open(newline="") as stream:
        contrasts = list(csv.DictReader(stream, delimiter="\t"))
    assert all(float(row["mean_delta_after_minus_before"]) == 0.0 for row in contrasts)
    assert all(int(row["ties"]) == 6 for row in contrasts)


def test_four_gpu_two_process_schedule_is_complete_and_starts_with_a_gate_wave():
    assert parse_gpus("4,5,6,7") == (4, 5, 6, 7)
    with pytest.raises(Exception, match="Exactly four"):
        parse_gpus("4,5,6")
    tasks = scheduled_tasks()
    assert len(tasks) == len({task.task_id for task in tasks}) == 270
    first = tasks[:8]
    assert Counter(task.dataset for task in first) == {"synthetic_liver": 4, "tus_rec_2024_qc": 4}
    assert Counter(task.family for task in first) == {
        "structural": 4,
        "sensitivity_plgr": 2,
        "sensitivity_cgas": 2,
    }


def test_single_result_acceptance_checks_config_checkpoint_receipt_and_frames(tmp_path):
    task = _task(all_tasks(), dataset="synthetic_liver", variant="A1P1C1")
    config = config_for_task(task, tmp_path)
    config.save_config()
    run = config.get_base_dir()
    checkpoint = run / "nerfstudio_models/step-000029999.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    contract = expected_contracts()[task.task_id]
    receipt_directory = run / "evaluation/step-29999"
    receipt_directory.mkdir(parents=True)
    metrics = {metric: 1.0 for metric in contract["required_metrics"]}
    with (receipt_directory / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_id", *contract["required_metrics"]])
        writer.writeheader()
        for frame_id in contract["frame_ids"]:
            writer.writerow({"frame_id": frame_id, **metrics})
    execution = {
        "python": "/frozen/python",
        "torch": "2.5.1+cu124",
        "torch_path": "/frozen/torch",
        "cuda_runtime": "12.4",
        "packages": {"numpy": "1.26.4", "torchvision": "0.20.1+cu124", "pyiqa": "0.1.7"},
        "sources": {
            name: {"root": f"/frozen/{name}", "commit": "a" * 40, "dirty": False, "tree_sha256": "b" * 64}
            for name in ("nerfstudio", "gsplat")
        },
        "toolchain": {},
        "cuda_visible_devices": "4",
    }
    receipt = {
        **{
            field: contract[field]
            for field in (
                "step",
                "dataset_version",
                "manifest_sha256",
                "parser_identity_sha256",
                "frame_ids",
                "metric_protocol",
                "scientific_config_sha256",
            )
        },
        "protocol_id": "add-ablation-native-afgm-v1",
        "protocol_task_id": task.task_id,
        "metrics": metrics,
        "execution": execution,
        "training_execution_chain": [execution],
    }
    receipt_path = receipt_directory / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    accepted, _ = validate_single_result(task.task_id, receipt_path, contract)
    assert accepted == metrics

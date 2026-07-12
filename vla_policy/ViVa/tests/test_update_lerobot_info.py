import ast
import dataclasses
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


MODULE_PATH = Path(__file__).parents[1] / "update_lerobot_info.py"
SPEC = importlib.util.spec_from_file_location("update_lerobot_info", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _load_advantage_prompt_transform():
    transforms_path = (
        Path(__file__).parents[2]
        / "openpi"
        / "src"
        / "openpi"
        / "transforms.py"
    )
    tree = ast.parse(
        transforms_path.read_text(encoding="utf-8"), filename=str(transforms_path)
    )
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "InjectAdvantagePrompt"
    )
    namespace = {
        "DataDict": dict,
        "DataTransformFn": object,
        "dataclasses": dataclasses,
        "np": np,
        "random": random,
    }
    exec(
        compile(ast.Module(body=[class_node], type_ignores=[]), str(transforms_path), "exec"),
        namespace,
    )
    return namespace["InjectAdvantagePrompt"]


InjectAdvantagePrompt = _load_advantage_prompt_transform()


def _write_dataset(tmp_path, file_rows, *, info_features=None, schema_metadata=None):
    root = tmp_path / "dataset"
    data_dir = root / "data" / "chunk-000"
    meta_dir = root / "meta"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    info = {
        "fps": 50,
        "features": info_features
        or {
            "observation.state": {
                "dtype": "float32",
                "shape": [2],
                "names": ["state"],
            }
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    paths = []
    for file_index, rows in enumerate(file_rows):
        arrays = {name: pa.array(values) for name, values in rows.items()}
        table = pa.table(arrays)
        if schema_metadata:
            table = table.replace_schema_metadata(schema_metadata)
        path = data_dir / f"episode_{file_index:06d}.parquet"
        pq.write_table(table, path)
        paths.append(path)
    return root, paths


def _base_rows(episode, task, frames, predictions):
    return {
        "episode_index": episode,
        "frame_index": frames,
        "task_index": task,
        "model_prediction": predictions,
        "untouched": list(range(len(frames))),
    }


def _read_columns(path):
    table = pq.read_table(path)
    advantages = np.asarray(table.column("advantage").to_pylist(), dtype=np.float32)
    indicators = np.asarray(
        table.column("advantage_indicator").to_pylist(), dtype=np.int64
    )
    return table, advantages, indicators


def test_single_episode_standard_computation():
    advantages, valid = MODULE.compute_episode_advantages(
        [10.0, 9.0, 6.0, 3.0],
        [0, 1, 2, 3],
        lookahead=2,
    )

    np.testing.assert_array_equal(advantages, [-6.0, -8.0, -4.0, 0.0])
    np.testing.assert_array_equal(valid, [True, True, True, False])


def test_lookahead_is_shortened_near_episode_end():
    advantages, _ = MODULE.compute_episode_advantages(
        [8.0, 5.0, 1.0],
        [0, 1, 2],
        lookahead=50,
    )

    np.testing.assert_array_equal(advantages, [-9.0, -5.0, 0.0])


def test_float32_advantage_overflow_fails_fast():
    with pytest.raises(MODULE.AdvantageError, match="float32 conversion"):
        MODULE.compute_episode_advantages(
            [3.0e38, -3.0e38],
            [0, 1],
            lookahead=1,
        )


def test_terminal_indicator_is_always_zero(tmp_path):
    root, paths = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], [0, 1], [0.0, 10.0])],
    )

    MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"0": -1000}',
    )
    _, advantages, indicators = _read_columns(paths[0])

    assert advantages[-1] == 0.0
    assert indicators[-1] == 0


def test_two_episodes_in_one_parquet_never_cross_boundaries(tmp_path):
    rows = _base_rows(
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [0, 1, 0, 1],
        [0.0, 100.0, -10000.0, -9990.0],
    )
    root, paths = _write_dataset(tmp_path, [rows])

    MODULE.process_dataset(
        root,
        lookahead=50,
        threshold_mode="fixed",
        thresholds_json='{"0": -100000}',
    )
    _, advantages, indicators = _read_columns(paths[0])

    np.testing.assert_array_equal(advantages, [99.0, 0.0, 9.0, 0.0])
    np.testing.assert_array_equal(indicators[[1, 3]], [0, 0])


def test_cross_episode_sentinel_would_be_obviously_wrong(tmp_path):
    rows = _base_rows(
        [10, 10, 11, 11],
        [2, 2, 2, 2],
        [0, 1, 0, 1],
        [5.0, 6.0, 1_000_000.0, 1_000_001.0],
    )
    root, paths = _write_dataset(tmp_path, [rows])

    MODULE.process_dataset(
        root,
        lookahead=2,
        threshold_mode="fixed",
        thresholds_json='{"2": 0}',
    )
    _, advantages, _ = _read_columns(paths[0])

    np.testing.assert_array_equal(advantages, [0.0, 0.0, 0.0, 0.0])
    assert float(np.abs(advantages).max()) < 10.0


def test_multiple_episodes_of_one_task_share_one_calibrated_threshold(tmp_path):
    root, _ = _write_dataset(
        tmp_path,
        [
            _base_rows([0, 0], [3, 3], [0, 1], [0.0, 5.0]),
            _base_rows([1, 1], [3, 3], [0, 1], [0.0, 1.0]),
        ],
    )

    MODULE.process_dataset(root, lookahead=1, percentile=50, threshold_mode="auto")
    thresholds = json.loads(
        (root / "meta" / "advantage_thresholds.json").read_text(encoding="utf-8")
    )

    assert thresholds["thresholds"] == {"3": pytest.approx(2.0)}
    assert thresholds["sample_counts"] == {"3": 2}


def test_two_tasks_use_different_fixed_thresholds(tmp_path):
    rows = _base_rows(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.0, 2.0, 0.0, 2.0],
    )
    root, paths = _write_dataset(tmp_path, [rows])

    MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"0": 0, "1": 2}',
    )
    _, _, indicators = _read_columns(paths[0])

    np.testing.assert_array_equal(indicators, [1, 0, 0, 0])


def test_task_percentile_aggregates_all_episodes_before_calibration():
    thresholds, counts = MODULE.calibrate_task_thresholds(
        {"0": [np.array([0.0, 100.0]), np.array([40.0])]},
        percentile=50,
    )

    assert thresholds["0"] == pytest.approx(40.0)
    assert counts["0"] == 3


def test_unsorted_frames_are_restored_to_original_row_order(tmp_path):
    rows = _base_rows(
        [0, 0, 0],
        [0, 0, 0],
        [2, 0, 1],
        [3.0, 10.0, 7.0],
    )
    root, paths = _write_dataset(tmp_path, [rows])

    MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"0": -100}',
    )
    _, advantages, indicators = _read_columns(paths[0])

    np.testing.assert_array_equal(advantages, [0.0, -4.0, -5.0])
    np.testing.assert_array_equal(indicators, [0, 1, 1])


def test_repeated_auto_runs_are_idempotent(tmp_path):
    metadata = {b"unit-test": b"preserve-me"}
    root, paths = _write_dataset(
        tmp_path,
        [_base_rows([0, 0, 0], [0, 0, 0], [0, 1, 2], [5.0, 3.0, 1.0])],
        schema_metadata=metadata,
    )

    MODULE.process_dataset(root, lookahead=1, threshold_mode="auto")
    first_table = pq.read_table(paths[0])
    threshold_bytes = (root / "meta" / "advantage_thresholds.json").read_bytes()
    MODULE.process_dataset(root, lookahead=1, threshold_mode="auto")
    second_table = pq.read_table(paths[0])

    assert first_table.equals(second_table)
    assert second_table.column_names.count("advantage") == 1
    assert second_table.column_names.count("advantage_indicator") == 1
    assert second_table.schema.metadata == metadata
    assert (root / "meta" / "advantage_thresholds.json").read_bytes() == threshold_bytes


def test_missing_model_prediction_fails_in_strict_mode(tmp_path):
    rows = _base_rows([0], [0], [0], [1.0])
    del rows["model_prediction"]
    root, _ = _write_dataset(tmp_path, [rows])

    with pytest.raises(MODULE.AdvantageError, match="model_prediction.*missing"):
        MODULE.process_dataset(root, threshold_mode="auto", strict=True)


def test_missing_frame_index_fails_in_strict_mode(tmp_path):
    rows = _base_rows([0], [0], [0], [1.0])
    del rows["frame_index"]
    root, _ = _write_dataset(tmp_path, [rows])

    with pytest.raises(MODULE.AdvantageError, match="frame_index.*missing"):
        MODULE.process_dataset(root, threshold_mode="auto", strict=True)


def test_unresolved_task_fails_in_strict_mode(tmp_path):
    rows = _base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])
    del rows["task_index"]
    root, _ = _write_dataset(tmp_path, [rows])

    with pytest.raises(MODULE.AdvantageError, match="cannot resolve task"):
        MODULE.process_dataset(root, threshold_mode="auto", strict=True)


def test_episode_task_can_be_resolved_from_lerobot_metadata(tmp_path):
    rows = _base_rows([4, 4], [0, 0], [0, 1], [0.0, 1.0])
    del rows["task_index"]
    root, _ = _write_dataset(tmp_path, [rows])
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 7, "task": "pick object"}) + "\n",
        encoding="utf-8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 4, "tasks": ["pick object"]}) + "\n",
        encoding="utf-8",
    )

    report = MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"7": 0}',
    )

    assert set(report["tasks"]) == {"7"}


def test_fixed_mode_missing_task_threshold_fails(tmp_path):
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [8, 8], [0, 1], [0.0, 1.0])],
    )

    with pytest.raises(MODULE.AdvantageError, match="Missing fixed thresholds.*8"):
        MODULE.process_dataset(
            root,
            lookahead=1,
            threshold_mode="fixed",
            thresholds_json='{"9": 0}',
        )


def test_fixed_mode_allows_explicit_default_threshold(tmp_path):
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [8, 8], [0, 1], [0.0, 1.0])],
    )

    report = MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        default_threshold=-0.25,
    )

    assert report["tasks"]["8"]["threshold"] == pytest.approx(-0.25)


def test_auto_rejects_incompatible_threshold_document(tmp_path):
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0, 0], [0, 0, 0], [0, 1, 2], [3.0, 2.0, 1.0])],
    )
    MODULE.process_dataset(root, lookahead=1, threshold_mode="auto")

    with pytest.raises(MODULE.AdvantageError, match="incompatible.*lookahead"):
        MODULE.process_dataset(root, lookahead=2, threshold_mode="auto")


def test_calibrate_requires_recalibrate_to_overwrite_existing_file(tmp_path):
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])],
    )
    MODULE.process_dataset(root, lookahead=1, threshold_mode="calibrate")

    with pytest.raises(MODULE.AdvantageError, match="--recalibrate"):
        MODULE.process_dataset(root, lookahead=1, threshold_mode="calibrate")

    MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="calibrate",
        recalibrate=True,
    )


def test_atomic_parquet_failure_preserves_original(tmp_path, monkeypatch):
    root, paths = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])],
    )
    del root
    original_bytes = paths[0].read_bytes()
    table = pq.read_table(paths[0]).append_column("new", pa.array([1, 2]))

    def fail_write(*args, **kwargs):
        del args, kwargs
        raise OSError("synthetic write failure")

    monkeypatch.setattr(MODULE.pq, "write_table", fail_write)
    with pytest.raises(OSError, match="synthetic write failure"):
        MODULE._atomic_write_parquet(table, paths[0])

    assert paths[0].read_bytes() == original_bytes
    assert not list(paths[0].parent.glob(f".{paths[0].name}.*.tmp"))


def test_info_update_preserves_unrelated_features(tmp_path):
    existing_feature = {"dtype": "float32", "shape": [2], "names": ["state"]}
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])],
        info_features={"observation.state": existing_feature},
    )

    MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"0": 0}',
    )
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))

    assert info["features"]["observation.state"] == existing_feature
    for feature in (
        "prediction",
        "model_prediction",
        "advantage",
        "advantage_indicator",
    ):
        assert feature in info["features"]


def test_indicator_dtype_value_domain_and_report(tmp_path):
    root, paths = _write_dataset(
        tmp_path,
        [_base_rows([0, 0, 0], [0, 0, 0], [0, 1, 2], [0.0, 4.0, 4.0])],
    )

    report = MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="fixed",
        thresholds_json='{"0": 0}',
    )
    table, advantages, indicators = _read_columns(paths[0])

    assert table.schema.field("advantage").type == pa.float32()
    assert table.schema.field("advantage_indicator").type == pa.int64()
    assert np.isfinite(advantages).all()
    assert set(np.unique(indicators)).issubset({0, 1})
    assert report["verification"]["status"] == "passed"
    assert report["global"]["nan_count"] == 0
    assert report["global"]["inf_count"] == 0
    assert (root / "meta" / "advantage_stats.json").exists()


@pytest.mark.parametrize(
    "frames, message",
    [([0, 0], "duplicates"), ([0, 2], "not contiguous")],
)
def test_invalid_frame_order_fails_strictly(tmp_path, frames, message):
    root, _ = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], frames, [0.0, 1.0])],
    )

    with pytest.raises(MODULE.AdvantageError, match=message):
        MODULE.process_dataset(root, threshold_mode="auto", strict=True)


def test_dry_run_writes_nothing(tmp_path):
    root, paths = _write_dataset(
        tmp_path,
        [_base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])],
    )

    report = MODULE.process_dataset(root, lookahead=1, threshold_mode="auto", dry_run=True)
    table = pq.read_table(paths[0])

    assert report["dry_run"] is True
    assert "advantage_indicator" not in table.column_names
    assert not (root / "meta" / "advantage_thresholds.json").exists()
    assert not (root / "meta" / "advantage_stats.json").exists()


def test_non_strict_mode_reports_and_skips_invalid_file(tmp_path):
    valid = _base_rows([0, 0], [0, 0], [0, 1], [0.0, 1.0])
    invalid = _base_rows([1, 1], [0, 0], [0, 1], [0.0, 1.0])
    del invalid["model_prediction"]
    root, paths = _write_dataset(tmp_path, [valid, invalid])

    report = MODULE.process_dataset(
        root,
        lookahead=1,
        threshold_mode="auto",
        strict=False,
    )

    assert report["global"]["processed_file_count"] == 1
    assert report["skipped_files"][0]["path"] == str(paths[1])
    assert "advantage_indicator" in pq.read_table(paths[0]).column_names
    assert "advantage_indicator" not in pq.read_table(paths[1]).column_names


@pytest.mark.parametrize(
    "indicator",
    [np.int64(1), np.array(1, dtype=np.int64), np.array([1], dtype=np.int64)],
)
def test_openpi_prompt_consumes_current_frame_scalar(indicator):
    transform = InjectAdvantagePrompt(dropout_prob=0.0)

    output = transform({"prompt": "Move", "advantage_indicator": indicator})

    assert output["prompt"] == "Move. Advantage: positive"


@pytest.mark.parametrize("indicator", [np.array([0, 1]), np.array([[1]]), 2, np.nan])
def test_openpi_prompt_rejects_invalid_indicator(indicator):
    transform = InjectAdvantagePrompt(dropout_prob=0.0)

    with pytest.raises(ValueError, match="advantage_indicator"):
        transform({"prompt": "Move", "advantage_indicator": indicator})


def test_openpi_fr3_config_injects_advantage_prompt_only_in_model_transform():
    config_path = (
        Path(__file__).parents[2]
        / "openpi"
        / "src"
        / "openpi"
        / "training"
        / "config.py"
    )
    tree = ast.parse(config_path.read_text(encoding="utf-8"), filename=str(config_path))
    fr3_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LeRobotFR3GripperDataConfig"
    )
    create_method = next(
        node
        for node in fr3_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "create"
    )
    inject_calls = [
        node
        for node in ast.walk(create_method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "InjectAdvantagePrompt"
    ]

    assert inject_calls == []


def test_openpi_loader_keeps_indicator_out_of_horizon_windows():
    loader_path = (
        Path(__file__).parents[2]
        / "openpi"
        / "src"
        / "openpi"
        / "training"
        / "data_loader.py"
    )
    source = loader_path.read_text(encoding="utf-8")

    assert 'delta_timestamps["advantage_indicator"]' not in source
    assert "current-frame scalar 'advantage_indicator'" in source

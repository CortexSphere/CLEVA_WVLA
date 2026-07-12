"""Annotate a LeRobot dataset with episode-safe temporal-difference Advantage."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


FORMULA_VERSION = "episode_td_v1"
FORMULA = "advantage_t = -h_t + V(e, t + h_t) - V(e, t)"
THRESHOLD_SCHEMA = "cleva.advantage_thresholds"
THRESHOLD_SCHEMA_VERSION = 1
REPORT_SCHEMA = "cleva.advantage_stats"
REPORT_SCHEMA_VERSION = 1


class AdvantageError(RuntimeError):
    """Raised when Advantage annotation cannot be completed safely."""


@dataclasses.dataclass(frozen=True)
class EpisodePlan:
    episode_id: str
    task_id: str
    row_indices: np.ndarray
    frame_indices: np.ndarray
    source_values: np.ndarray
    advantages: np.ndarray
    valid_mask: np.ndarray


@dataclasses.dataclass(frozen=True)
class FilePlan:
    path: Path
    relative_path: str
    row_count: int
    schema_metadata: Mapping[bytes, bytes] | None
    episodes: tuple[EpisodePlan, ...]


@dataclasses.dataclass
class DatasetAnalysis:
    root: Path
    plans: list[FilePlan]
    task_values: dict[str, list[np.ndarray]]
    skipped_files: list[dict[str, str]]
    discovered_file_count: int
    dataset_fingerprint: str

    @property
    def observed_tasks(self) -> set[str]:
        return {episode.task_id for plan in self.plans for episode in plan.episodes}

    @property
    def episode_count(self) -> int:
        return sum(len(plan.episodes) for plan in self.plans)

    @property
    def frame_count(self) -> int:
        return sum(plan.row_count for plan in self.plans)


def _normalize_identifier(value: Any, *, context: str) -> str:
    value = _scalar_value(value, context=context)
    if value is None:
        raise AdvantageError(f"{context} is null")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise AdvantageError(f"{context} is not finite: {value!r}")
        if float(value).is_integer():
            value = int(value)
    text = str(value).strip()
    if not text:
        raise AdvantageError(f"{context} is empty")
    return text


def _scalar_value(value: Any, *, context: str) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value, dtype=object)
        if array.size != 1:
            raise AdvantageError(
                f"{context} must be scalar or length one, got shape {array.shape}"
            )
        return _scalar_value(array.reshape(-1)[0], context=context)
    return value


def _numeric_values(values: Iterable[Any], *, context: str) -> np.ndarray:
    result = []
    for index, value in enumerate(values):
        scalar = _scalar_value(value, context=f"{context} row {index}")
        try:
            result.append(float(scalar))
        except (TypeError, ValueError) as exc:
            raise AdvantageError(
                f"{context} row {index} is not numeric: {scalar!r}"
            ) from exc
    return np.asarray(result, dtype=np.float64)


def _integer_frame_values(values: Iterable[Any], *, context: str) -> np.ndarray:
    numeric = _numeric_values(values, context=context)
    if not np.isfinite(numeric).all():
        raise AdvantageError(f"{context} contains NaN or Inf")
    if not np.equal(numeric, np.floor(numeric)).all():
        raise AdvantageError(f"{context} must contain integer frame indices")
    return numeric.astype(np.int64)


def compute_episode_advantages(
    model_predictions: Iterable[Any],
    frame_indices: Iterable[Any],
    lookahead: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Advantage within one episode and restore the input row order.

    For sorted episode position t, h_t = min(lookahead, T - 1 - t) and
    advantage_t = -h_t + V(t + h_t) - V(t). The returned validity mask is
    false only where h_t is zero, so terminal frames never calibrate thresholds.
    """
    if lookahead <= 0:
        raise ValueError(f"lookahead must be positive, got {lookahead}")

    values = _numeric_values(model_predictions, context="model_prediction")
    frames = _integer_frame_values(frame_indices, context="frame_index")
    if values.ndim != 1 or frames.ndim != 1 or len(values) != len(frames):
        raise AdvantageError("model_prediction and frame_index must be equal-length vectors")
    if len(values) == 0:
        raise AdvantageError("episode contains no frames")
    if not np.isfinite(values).all():
        raise AdvantageError("model_prediction contains NaN or Inf")

    order = np.argsort(frames, kind="stable")
    sorted_frames = frames[order]
    if np.any(np.diff(sorted_frames) == 0):
        duplicates = sorted_frames[:-1][np.diff(sorted_frames) == 0]
        raise AdvantageError(f"frame_index contains duplicates: {duplicates.tolist()}")
    if len(sorted_frames) > 1 and not np.all(np.diff(sorted_frames) == 1):
        raise AdvantageError(
            f"frame_index is not contiguous: {sorted_frames.tolist()}"
        )

    sorted_values = values[order]
    positions = np.arange(len(sorted_values), dtype=np.int64)
    horizons = np.minimum(lookahead, len(sorted_values) - 1 - positions)
    future_positions = positions + horizons
    with np.errstate(over="ignore", invalid="ignore"):
        sorted_advantages = (
            -horizons.astype(np.float64)
            + sorted_values[future_positions]
            - sorted_values
        ).astype(np.float32)
    if not np.isfinite(sorted_advantages).all():
        raise AdvantageError("Advantage is not finite after float32 conversion")
    sorted_valid = horizons > 0

    advantages = np.empty(len(values), dtype=np.float32)
    valid_mask = np.empty(len(values), dtype=bool)
    advantages[order] = sorted_advantages
    valid_mask[order] = sorted_valid
    return advantages, valid_mask


def calibrate_task_thresholds(
    task_episode_values: Mapping[str, Iterable[np.ndarray]],
    percentile: float = 30.0,
    *,
    default_threshold: float | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Calibrate one percentile threshold from all valid episodes of each task."""
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")

    thresholds: dict[str, float] = {}
    sample_counts: dict[str, int] = {}
    for task_id in sorted(task_episode_values):
        chunks = [np.asarray(chunk, dtype=np.float32) for chunk in task_episode_values[task_id]]
        values = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if not np.isfinite(values).all():
            raise AdvantageError(
                f"Task {task_id!r} contains non-finite Advantage samples"
            )
        sample_counts[task_id] = int(values.size)
        if values.size == 0:
            if default_threshold is None:
                raise AdvantageError(
                    f"Task {task_id!r} has no non-terminal Advantage samples to calibrate"
                )
            thresholds[task_id] = float(default_threshold)
        else:
            thresholds[task_id] = float(np.percentile(values, percentile))
    return thresholds, sample_counts


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AdvantageError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise AdvantageError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def load_episode_task_map(dataset_root: Path) -> dict[str, str]:
    """Load episode-to-task metadata used when task columns are unavailable."""
    meta_dir = dataset_root / "meta"
    task_name_to_id: dict[str, str] = {}
    tasks_path = meta_dir / "tasks.jsonl"
    if tasks_path.exists():
        for row in _read_jsonl(tasks_path):
            raw_id = row.get("task_index", row.get("task_id"))
            raw_name = row.get("task", row.get("name"))
            if raw_id is None or raw_name is None:
                continue
            task_id = _normalize_identifier(raw_id, context=f"{tasks_path} task id")
            task_name_to_id[str(raw_name)] = task_id

    episodes_path = meta_dir / "episodes.jsonl"
    if not episodes_path.exists():
        return {}

    mapping: dict[str, str] = {}
    for row in _read_jsonl(episodes_path):
        raw_episode = row.get("episode_index", row.get("episode_id"))
        if raw_episode is None:
            continue
        episode_id = _normalize_identifier(
            raw_episode, context=f"{episodes_path} episode id"
        )

        raw_task = row.get("task_index", row.get("task_id"))
        if raw_task is None:
            raw_task = row.get("task")
        if raw_task is None and "tasks" in row:
            tasks = row["tasks"]
            if isinstance(tasks, (list, tuple)) and len(tasks) == 1:
                raw_task = tasks[0]
        if raw_task is None:
            continue

        if isinstance(raw_task, str) and raw_task in task_name_to_id:
            task_id = task_name_to_id[raw_task]
        else:
            task_id = _normalize_identifier(
                raw_task, context=f"{episodes_path} task for episode {episode_id}"
            )
        mapping[episode_id] = task_id
    return mapping


def _unique_column_values(table: pa.Table, name: str, *, path: Path) -> list[Any]:
    count = table.column_names.count(name)
    if count == 0:
        raise AdvantageError(f"{path}: required column {name!r} is missing")
    if count > 1:
        raise AdvantageError(f"{path}: required column {name!r} is duplicated")
    return table.column(name).to_pylist()


def _resolve_episode_task(
    table: pa.Table,
    row_indices: np.ndarray,
    episode_id: str,
    episode_task_map: Mapping[str, str],
    *,
    path: Path,
) -> str:
    for column_name in ("task_index", "task_id"):
        if table.column_names.count(column_name) == 1:
            raw_values = table.column(column_name).to_pylist()
            task_ids = {
                _normalize_identifier(
                    raw_values[int(row)],
                    context=f"{path} episode {episode_id} {column_name}",
                )
                for row in row_indices
            }
            if len(task_ids) != 1:
                raise AdvantageError(
                    f"{path}: episode {episode_id} contains multiple {column_name} values: "
                    f"{sorted(task_ids)}"
                )
            return next(iter(task_ids))
        if table.column_names.count(column_name) > 1:
            raise AdvantageError(f"{path}: task column {column_name!r} is duplicated")

    if episode_id in episode_task_map:
        return episode_task_map[episode_id]
    raise AdvantageError(
        f"{path}: cannot resolve task for episode {episode_id}; expected task_index, "
        "task_id, or meta/episodes.jsonl mapping"
    )


def _analyze_parquet(
    path: Path,
    root: Path,
    episode_task_map: Mapping[str, str],
    source_column: str,
    lookahead: int,
) -> FilePlan:
    table = pq.read_table(path)
    if table.num_rows == 0:
        raise AdvantageError(f"{path}: Parquet file is empty")

    episode_raw = _unique_column_values(table, "episode_index", path=path)
    frame_raw = _unique_column_values(table, "frame_index", path=path)
    source_raw = _unique_column_values(table, source_column, path=path)
    episode_ids = [
        _normalize_identifier(value, context=f"{path} episode_index")
        for value in episode_raw
    ]
    frame_values = _integer_frame_values(frame_raw, context=f"{path} frame_index")
    source_values = _numeric_values(source_raw, context=f"{path} {source_column}")
    if not np.isfinite(source_values).all():
        nan_count = int(np.isnan(source_values).sum())
        inf_count = int(np.isinf(source_values).sum())
        raise AdvantageError(
            f"{path}: {source_column} contains NaN/Inf "
            f"(nan_count={nan_count}, inf_count={inf_count})"
        )

    rows_by_episode: dict[str, list[int]] = defaultdict(list)
    for row_index, episode_id in enumerate(episode_ids):
        rows_by_episode[episode_id].append(row_index)

    episodes = []
    for episode_id in sorted(rows_by_episode):
        rows = np.asarray(rows_by_episode[episode_id], dtype=np.int64)
        task_id = _resolve_episode_task(
            table,
            rows,
            episode_id,
            episode_task_map,
            path=path,
        )
        episode_source = source_values[rows]
        episode_frames = frame_values[rows]
        try:
            advantages, valid_mask = compute_episode_advantages(
                episode_source,
                episode_frames,
                lookahead,
            )
        except (AdvantageError, ValueError) as exc:
            raise AdvantageError(f"{path}: episode {episode_id}: {exc}") from exc
        episodes.append(
            EpisodePlan(
                episode_id=episode_id,
                task_id=task_id,
                row_indices=rows,
                frame_indices=episode_frames,
                source_values=episode_source,
                advantages=advantages,
                valid_mask=valid_mask,
            )
        )

    relative_path = path.relative_to(root).as_posix()
    metadata = dict(table.schema.metadata) if table.schema.metadata else None
    return FilePlan(
        path=path,
        relative_path=relative_path,
        row_count=table.num_rows,
        schema_metadata=metadata,
        episodes=tuple(episodes),
    )


def discover_parquet_files(dataset_root: Path) -> list[Path]:
    data_dir = dataset_root / "data"
    search_root = data_dir if data_dir.is_dir() else dataset_root
    return sorted(path for path in search_root.rglob("*.parquet") if path.is_file())


def _fingerprint_analysis(root: Path, plans: Iterable[FilePlan]) -> str:
    digest = hashlib.sha256()
    digest.update(FORMULA_VERSION.encode("utf-8"))
    for plan in sorted(plans, key=lambda item: item.relative_path):
        digest.update(plan.relative_path.encode("utf-8"))
        digest.update(str(plan.row_count).encode("ascii"))
        for episode in sorted(plan.episodes, key=lambda item: item.episode_id):
            digest.update(episode.episode_id.encode("utf-8"))
            digest.update(episode.task_id.encode("utf-8"))
            order = np.argsort(episode.frame_indices, kind="stable")
            digest.update(episode.frame_indices[order].astype("<i8").tobytes())
            digest.update(episode.source_values[order].astype("<f8").tobytes())
    digest.update(str(root.resolve()).encode("utf-8"))
    return digest.hexdigest()


def analyze_dataset(
    dataset_root: Path,
    *,
    source_column: str = "model_prediction",
    lookahead: int = 50,
    strict: bool = True,
) -> DatasetAnalysis:
    """First pass: compute raw per-episode Advantage without writing files."""
    root = dataset_root.resolve()
    parquet_files = discover_parquet_files(root)
    if not parquet_files:
        raise AdvantageError(f"No Parquet files found under {root}")

    episode_task_map = load_episode_task_map(root)
    plans: list[FilePlan] = []
    skipped_files: list[dict[str, str]] = []
    seen_episodes: dict[str, Path] = {}
    for path in parquet_files:
        try:
            plan = _analyze_parquet(
                path,
                root,
                episode_task_map,
                source_column,
                lookahead,
            )
            collisions = [
                (episode.episode_id, seen_episodes[episode.episode_id])
                for episode in plan.episodes
                if episode.episode_id in seen_episodes
                and seen_episodes[episode.episode_id] != path
            ]
            if collisions:
                episode_id, previous_path = collisions[0]
                raise AdvantageError(
                    f"episode {episode_id} is split across {previous_path} and {path}"
                )
            for episode in plan.episodes:
                seen_episodes[episode.episode_id] = path
            plans.append(plan)
        except Exception as exc:
            if strict:
                if isinstance(exc, AdvantageError):
                    raise
                raise AdvantageError(f"Failed to analyze {path}: {exc}") from exc
            skipped_files.append({"path": str(path), "reason": str(exc)})

    if not plans:
        raise AdvantageError("No valid Parquet files remain after validation")

    task_values: dict[str, list[np.ndarray]] = defaultdict(list)
    for plan in plans:
        for episode in plan.episodes:
            task_values[episode.task_id].append(
                episode.advantages[episode.valid_mask].astype(np.float32, copy=False)
            )

    return DatasetAnalysis(
        root=root,
        plans=plans,
        task_values=dict(task_values),
        skipped_files=skipped_files,
        discovered_file_count=len(parquet_files),
        dataset_fingerprint=_fingerprint_analysis(root, plans),
    )


def _parse_threshold_mapping(payload: Any, *, source: str) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise AdvantageError(f"Thresholds from {source} must be a JSON object")
    thresholds = payload.get("thresholds", payload)
    if not isinstance(thresholds, dict):
        raise AdvantageError(f"Thresholds from {source} must be a JSON object")

    result = {}
    for raw_task, raw_threshold in thresholds.items():
        task_id = _normalize_identifier(raw_task, context=f"{source} task id")
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError) as exc:
            raise AdvantageError(
                f"Threshold for task {task_id!r} in {source} is not numeric"
            ) from exc
        if not math.isfinite(threshold):
            raise AdvantageError(
                f"Threshold for task {task_id!r} in {source} is not finite"
            )
        result[task_id] = threshold
    return result


def _load_threshold_file(path: Path) -> tuple[dict[str, float], dict[str, Any], bool]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvantageError(f"Could not load threshold file {path}: {exc}") from exc
    is_document = isinstance(payload, dict) and "thresholds" in payload
    return _parse_threshold_mapping(payload, source=str(path)), payload, is_document


def _validate_threshold_document(
    document: Mapping[str, Any],
    *,
    source_column: str,
    lookahead: int,
) -> None:
    expected = {
        "schema": THRESHOLD_SCHEMA,
        "schema_version": THRESHOLD_SCHEMA_VERSION,
        "source_column": source_column,
        "lookahead": lookahead,
        "formula_version": FORMULA_VERSION,
    }
    mismatches = []
    for key, expected_value in expected.items():
        actual_value = document.get(key)
        if actual_value != expected_value:
            mismatches.append(f"{key}: stored={actual_value!r}, requested={expected_value!r}")
    if mismatches:
        raise AdvantageError(
            "Threshold file is incompatible with this run ("
            + "; ".join(mismatches)
            + "). Use calibrate mode with --recalibrate."
        )


def _threshold_document(
    analysis: DatasetAnalysis,
    thresholds: Mapping[str, float],
    sample_counts: Mapping[str, int],
    *,
    source_column: str,
    lookahead: int,
    percentile: float,
    generation_mode: str,
) -> dict[str, Any]:
    return {
        "schema": THRESHOLD_SCHEMA,
        "schema_version": THRESHOLD_SCHEMA_VERSION,
        "formula": FORMULA,
        "formula_version": FORMULA_VERSION,
        "source_column": source_column,
        "lookahead": lookahead,
        "percentile": percentile,
        "generation_mode": generation_mode,
        "thresholds": {task: float(thresholds[task]) for task in sorted(thresholds)},
        "sample_counts": {task: int(sample_counts.get(task, 0)) for task in sorted(thresholds)},
        "dataset": {
            "path": str(analysis.root),
            "fingerprint_sha256": analysis.dataset_fingerprint,
            "parquet_file_count": len(analysis.plans),
            "episode_count": analysis.episode_count,
            "frame_count": analysis.frame_count,
        },
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def resolve_task_thresholds(
    analysis: DatasetAnalysis,
    *,
    mode: str,
    threshold_file: Path,
    thresholds_json: str | None,
    default_threshold: float | None,
    percentile: float,
    source_column: str,
    lookahead: int,
    recalibrate: bool,
) -> tuple[dict[str, float], dict[str, int], str, dict[str, Any] | None]:
    """Load or calibrate fixed task thresholds without writing them."""
    if mode not in {"auto", "fixed", "calibrate"}:
        raise ValueError(f"Unsupported threshold mode: {mode}")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")
    if default_threshold is not None and not math.isfinite(default_threshold):
        raise ValueError("default_threshold must be finite")
    if thresholds_json is not None and mode != "fixed":
        raise AdvantageError("--thresholds-json is only valid in fixed mode")
    if recalibrate and mode == "fixed":
        raise AdvantageError("--recalibrate cannot be used in fixed mode")

    observed_tasks = analysis.observed_tasks
    thresholds: dict[str, float]
    sample_counts: dict[str, int] = {}
    document_to_write: dict[str, Any] | None = None

    should_calibrate = mode == "calibrate" or (
        mode == "auto" and (recalibrate or not threshold_file.exists())
    )
    if should_calibrate:
        if mode == "calibrate" and threshold_file.exists() and not recalibrate:
            raise AdvantageError(
                f"Threshold file already exists at {threshold_file}; pass --recalibrate to overwrite it"
            )
        thresholds, sample_counts = calibrate_task_thresholds(
            analysis.task_values,
            percentile,
            default_threshold=default_threshold,
        )
        generation_mode = "calibrate" if mode == "calibrate" else "auto-calibrate"
        document_to_write = _threshold_document(
            analysis,
            thresholds,
            sample_counts,
            source_column=source_column,
            lookahead=lookahead,
            percentile=percentile,
            generation_mode=generation_mode,
        )
    elif mode == "auto":
        thresholds, document, is_document = _load_threshold_file(threshold_file)
        if not is_document:
            raise AdvantageError(
                f"Auto mode requires a versioned threshold document at {threshold_file}; "
                "use calibrate mode with --recalibrate to replace the legacy mapping"
            )
        _validate_threshold_document(
            document,
            source_column=source_column,
            lookahead=lookahead,
        )
        raw_counts = document.get("sample_counts", {})
        if isinstance(raw_counts, dict):
            sample_counts = {str(key): int(value) for key, value in raw_counts.items()}
        generation_mode = "auto-fixed"
    else:
        thresholds = {}
        if threshold_file.exists():
            file_thresholds, document, is_document = _load_threshold_file(threshold_file)
            if is_document:
                _validate_threshold_document(
                    document,
                    source_column=source_column,
                    lookahead=lookahead,
                )
                raw_counts = document.get("sample_counts", {})
                if isinstance(raw_counts, dict):
                    sample_counts = {str(key): int(value) for key, value in raw_counts.items()}
            thresholds.update(file_thresholds)
        if thresholds_json is not None:
            try:
                inline_payload = json.loads(thresholds_json)
            except json.JSONDecodeError as exc:
                raise AdvantageError(f"Invalid --thresholds-json: {exc}") from exc
            thresholds.update(
                _parse_threshold_mapping(inline_payload, source="--thresholds-json")
            )
        generation_mode = "fixed"

    missing_tasks = sorted(observed_tasks - thresholds.keys())
    if missing_tasks and default_threshold is None:
        raise AdvantageError(
            "Missing fixed thresholds for observed tasks: " + ", ".join(missing_tasks)
        )
    for task_id in missing_tasks:
        thresholds[task_id] = float(default_threshold)
        sample_counts.setdefault(task_id, 0)

    for task_id in observed_tasks:
        threshold = thresholds[task_id]
        if not math.isfinite(float(threshold)):
            raise AdvantageError(f"Threshold for task {task_id!r} is not finite")
    return thresholds, sample_counts, generation_mode, document_to_write


def _replace_or_append_column(
    table: pa.Table,
    name: str,
    values: pa.Array,
) -> pa.Table:
    indices = [index for index, column_name in enumerate(table.column_names) if column_name == name]
    if len(indices) == 1:
        return table.set_column(indices[0], name, values)
    for index in reversed(indices):
        table = table.remove_column(index)
    return table.append_column(name, values)


def _atomic_write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        pq.write_table(table, temporary_path)
        if path.exists():
            os.chmod(temporary_path, stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.close(file_descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _build_file_outputs(
    plan: FilePlan,
    thresholds: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.empty(plan.row_count, dtype=np.float32)
    indicators = np.zeros(plan.row_count, dtype=np.int64)
    for episode in plan.episodes:
        advantages[episode.row_indices] = episode.advantages
        valid_rows = episode.row_indices[episode.valid_mask]
        indicators[valid_rows] = (
            episode.advantages[episode.valid_mask] >= thresholds[episode.task_id]
        ).astype(np.int64)
    return advantages, indicators


def write_annotations(
    analysis: DatasetAnalysis,
    thresholds: Mapping[str, float],
    *,
    advantage_column: str,
    indicator_column: str,
    strict: bool,
) -> list[dict[str, str]]:
    """Second pass: atomically replace Advantage columns in each Parquet file."""
    failed_files: list[dict[str, str]] = []
    for plan in analysis.plans:
        try:
            table = pq.read_table(plan.path)
            if table.num_rows != plan.row_count:
                raise AdvantageError(
                    f"row count changed between passes: {plan.row_count} -> {table.num_rows}"
                )
            advantages, indicators = _build_file_outputs(plan, thresholds)
            table = _replace_or_append_column(
                table,
                advantage_column,
                pa.array(advantages, type=pa.float32()),
            )
            table = _replace_or_append_column(
                table,
                indicator_column,
                pa.array(indicators, type=pa.int64()),
            )
            _atomic_write_parquet(table, plan.path)
        except Exception as exc:
            failure = {"path": str(plan.path), "reason": str(exc)}
            failed_files.append(failure)
            if strict:
                raise AdvantageError(
                    f"Failed to write annotations to {plan.path}: {exc}"
                ) from exc
    return failed_files


FEATURE_DEFINITIONS = {
    "prediction": {"dtype": "float64", "shape": [1], "names": ["prediction"]},
    "model_prediction": {
        "dtype": "float64",
        "shape": [1],
        "names": ["model_prediction"],
    },
    "advantage": {"dtype": "float32", "shape": [1], "names": ["advantage"]},
    "advantage_indicator": {
        "dtype": "int64",
        "shape": [1],
        "names": ["advantage_indicator"],
    },
}


def _load_info(info_path: Path) -> dict[str, Any]:
    if not info_path.exists():
        raise AdvantageError(f"LeRobot metadata file is missing: {info_path}")
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdvantageError(f"Could not load {info_path}: {exc}") from exc
    if not isinstance(info, dict):
        raise AdvantageError(f"Expected a JSON object in {info_path}")
    features = info.get("features")
    if features is not None and not isinstance(features, dict):
        raise AdvantageError(f"Expected features to be an object in {info_path}")
    return info


def update_info_metadata(
    info_path: Path,
    info: Mapping[str, Any] | None = None,
    *,
    advantage_column: str = "advantage",
    indicator_column: str = "advantage_indicator",
) -> None:
    updated = dict(info if info is not None else _load_info(info_path))
    features = dict(updated.get("features", {}))
    definitions = dict(FEATURE_DEFINITIONS)
    definitions[advantage_column] = {
        "dtype": "float32",
        "shape": [1],
        "names": [advantage_column],
    }
    definitions[indicator_column] = {
        "dtype": "int64",
        "shape": [1],
        "names": [indicator_column],
    }
    for name, definition in definitions.items():
        features[name] = definition
    updated["features"] = features
    _atomic_write_json(updated, info_path)


def _column_as_numpy(table: pa.Table, name: str, *, dtype: Any) -> np.ndarray:
    values = _unique_column_values(table, name, path=Path("<verification>"))
    return np.asarray([_scalar_value(value, context=name) for value in values], dtype=dtype)


def verify_dataset(
    analysis: DatasetAnalysis,
    thresholds: Mapping[str, float],
    *,
    source_column: str,
    lookahead: int,
    advantage_column: str,
    indicator_column: str,
    failed_files: Iterable[Mapping[str, str]] = (),
    sample_limit: int = 8,
) -> dict[str, Any]:
    """Verify persisted columns, metadata, labels, and sampled episode formulas."""
    failed_paths = {str(item["path"]) for item in failed_files}
    sampled_candidates = [
        (plan.relative_path, episode.episode_id)
        for plan in analysis.plans
        if str(plan.path) not in failed_paths
        for episode in plan.episodes
    ]
    sampled = set(sorted(sampled_candidates)[:sample_limit])
    verified_files = 0
    verified_episodes = 0

    for plan in analysis.plans:
        if str(plan.path) in failed_paths:
            continue
        table = pq.read_table(plan.path)
        if table.num_rows != plan.row_count:
            raise AdvantageError(f"Verification failed for {plan.path}: row count changed")
        if table.schema.metadata != plan.schema_metadata:
            raise AdvantageError(
                f"Verification failed for {plan.path}: schema metadata changed"
            )
        for name in (source_column, advantage_column, indicator_column):
            if table.column_names.count(name) != 1:
                raise AdvantageError(
                    f"Verification failed for {plan.path}: expected one {name!r} column"
                )
        if table.schema.field(advantage_column).type != pa.float32():
            raise AdvantageError(f"{plan.path}: {advantage_column} is not float32")
        if table.schema.field(indicator_column).type != pa.int64():
            raise AdvantageError(f"{plan.path}: {indicator_column} is not int64")

        stored_advantages = _column_as_numpy(table, advantage_column, dtype=np.float32)
        stored_indicators = _column_as_numpy(table, indicator_column, dtype=np.int64)
        if not np.isfinite(stored_advantages).all():
            raise AdvantageError(f"{plan.path}: {advantage_column} contains NaN or Inf")
        if not set(np.unique(stored_indicators)).issubset({0, 1}):
            raise AdvantageError(f"{plan.path}: {indicator_column} is outside {{0, 1}}")

        expected_advantages, expected_indicators = _build_file_outputs(plan, thresholds)
        np.testing.assert_allclose(stored_advantages, expected_advantages, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(stored_indicators, expected_indicators)

        source_values = _numeric_values(
            _unique_column_values(table, source_column, path=plan.path),
            context=f"{plan.path} {source_column}",
        )
        frame_values = _integer_frame_values(
            _unique_column_values(table, "frame_index", path=plan.path),
            context=f"{plan.path} frame_index",
        )
        for episode in plan.episodes:
            if (plan.relative_path, episode.episode_id) not in sampled:
                continue
            recalculated, valid_mask = compute_episode_advantages(
                source_values[episode.row_indices],
                frame_values[episode.row_indices],
                lookahead,
            )
            np.testing.assert_allclose(
                stored_advantages[episode.row_indices],
                recalculated,
                rtol=0.0,
                atol=0.0,
            )
            terminal_rows = episode.row_indices[~valid_mask]
            if np.any(stored_indicators[terminal_rows] != 0):
                raise AdvantageError(
                    f"{plan.path}: episode {episode.episode_id} terminal indicator is not zero"
                )
            verified_episodes += 1
        verified_files += 1

    info = _load_info(analysis.root / "meta" / "info.json")
    features = info.get("features", {})
    for name in ("prediction", "model_prediction", advantage_column, indicator_column):
        if name not in features:
            raise AdvantageError(f"meta/info.json does not register feature {name!r}")
    missing_thresholds = analysis.observed_tasks - thresholds.keys()
    if missing_thresholds:
        raise AdvantageError(
            "Verification found tasks without thresholds: "
            + ", ".join(sorted(missing_thresholds))
        )
    return {
        "status": "passed",
        "verified_file_count": verified_files,
        "formula_sample_episode_count": verified_episodes,
        "episode_boundary_check": "passed",
    }


def build_report(
    analysis: DatasetAnalysis,
    thresholds: Mapping[str, float],
    *,
    source_column: str,
    lookahead: int,
    percentile: float,
    requested_mode: str,
    generation_mode: str,
    threshold_file: Path,
    failed_files: list[dict[str, str]],
    verification: Mapping[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    task_advantages: dict[str, list[np.ndarray]] = defaultdict(list)
    task_valid: dict[str, int] = defaultdict(int)
    task_positive: dict[str, int] = defaultdict(int)
    task_frames: dict[str, int] = defaultdict(int)
    task_episodes: dict[str, int] = defaultdict(int)
    failed_paths = {str(item["path"]) for item in failed_files}

    for plan in analysis.plans:
        if str(plan.path) in failed_paths:
            continue
        _, indicators = _build_file_outputs(plan, thresholds)
        for episode in plan.episodes:
            task_id = episode.task_id
            task_advantages[task_id].append(episode.advantages)
            task_valid[task_id] += int(episode.valid_mask.sum())
            task_positive[task_id] += int(indicators[episode.row_indices].sum())
            task_frames[task_id] += len(episode.row_indices)
            task_episodes[task_id] += 1

    task_stats = {}
    total_nan = 0
    total_inf = 0
    for task_id in sorted(task_advantages):
        values = np.concatenate(task_advantages[task_id]).astype(np.float64)
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        total_nan += nan_count
        total_inf += inf_count
        finite = values[np.isfinite(values)]
        frame_count = task_frames[task_id]
        task_stats[task_id] = {
            "episode_count": task_episodes[task_id],
            "frame_count": frame_count,
            "threshold": float(thresholds[task_id]),
            "valid_count": task_valid[task_id],
            "positive_count": task_positive[task_id],
            "positive_ratio": (
                task_positive[task_id] / frame_count if frame_count else 0.0
            ),
            "advantage_min": float(finite.min()) if finite.size else None,
            "advantage_max": float(finite.max()) if finite.size else None,
            "advantage_mean": float(finite.mean()) if finite.size else None,
            "advantage_std": float(finite.std()) if finite.size else None,
            "nan_count": nan_count,
            "inf_count": inf_count,
        }

    successful_plans = [plan for plan in analysis.plans if str(plan.path) not in failed_paths]
    return {
        "schema": REPORT_SCHEMA,
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_path": str(analysis.root),
        "dataset_fingerprint_sha256": analysis.dataset_fingerprint,
        "formula": FORMULA,
        "formula_version": FORMULA_VERSION,
        "source_column": source_column,
        "lookahead": lookahead,
        "threshold_mode": requested_mode,
        "threshold_generation_mode": generation_mode,
        "threshold_file": str(threshold_file),
        "percentile": percentile,
        "dry_run": dry_run,
        "global": {
            "discovered_file_count": analysis.discovered_file_count,
            "processed_file_count": len(successful_plans),
            "episode_count": sum(len(plan.episodes) for plan in successful_plans),
            "frame_count": sum(plan.row_count for plan in successful_plans),
            "nan_count": total_nan,
            "inf_count": total_inf,
        },
        "tasks": task_stats,
        "skipped_files": analysis.skipped_files,
        "failed_files": failed_files,
        "verification": dict(verification),
    }


def process_dataset(
    data_path: str | Path,
    *,
    source_column: str = "model_prediction",
    lookahead: int = 50,
    threshold_mode: str = "auto",
    threshold_file: str | Path | None = None,
    thresholds_json: str | None = None,
    default_threshold: float | None = None,
    percentile: float = 30.0,
    recalibrate: bool = False,
    dry_run: bool = False,
    strict: bool = True,
    report_path: str | Path | None = None,
    advantage_column: str = "advantage",
    indicator_column: str = "advantage_indicator",
) -> dict[str, Any]:
    """Run the complete two-pass Advantage annotation pipeline."""
    root = Path(data_path).resolve()
    if not root.is_dir():
        raise AdvantageError(f"Dataset path is not a directory: {root}")
    if not source_column or not advantage_column or not indicator_column:
        raise ValueError("Column names must be non-empty")
    if advantage_column == indicator_column:
        raise ValueError("advantage_column and indicator_column must differ")

    threshold_path = (
        Path(threshold_file).resolve()
        if threshold_file is not None
        else root / "meta" / "advantage_thresholds.json"
    )
    stats_path = (
        Path(report_path).resolve()
        if report_path is not None
        else root / "meta" / "advantage_stats.json"
    )
    if threshold_path == stats_path:
        raise ValueError("threshold_file and report_path must differ")

    info_path = root / "meta" / "info.json"
    info = _load_info(info_path)
    analysis = analyze_dataset(
        root,
        source_column=source_column,
        lookahead=lookahead,
        strict=strict,
    )
    thresholds, _, generation_mode, threshold_document = resolve_task_thresholds(
        analysis,
        mode=threshold_mode,
        threshold_file=threshold_path,
        thresholds_json=thresholds_json,
        default_threshold=default_threshold,
        percentile=percentile,
        source_column=source_column,
        lookahead=lookahead,
        recalibrate=recalibrate,
    )

    failed_files: list[dict[str, str]] = []
    if dry_run:
        verification = {
            "status": "dry-run",
            "verified_file_count": 0,
            "formula_sample_episode_count": min(analysis.episode_count, 8),
            "episode_boundary_check": "computed-in-memory",
        }
    else:
        if threshold_document is not None:
            _atomic_write_json(threshold_document, threshold_path)
        failed_files = write_annotations(
            analysis,
            thresholds,
            advantage_column=advantage_column,
            indicator_column=indicator_column,
            strict=strict,
        )
        update_info_metadata(
            info_path,
            info,
            advantage_column=advantage_column,
            indicator_column=indicator_column,
        )
        verification = verify_dataset(
            analysis,
            thresholds,
            source_column=source_column,
            lookahead=lookahead,
            advantage_column=advantage_column,
            indicator_column=indicator_column,
            failed_files=failed_files,
        )

    report = build_report(
        analysis,
        thresholds,
        source_column=source_column,
        lookahead=lookahead,
        percentile=percentile,
        requested_mode=threshold_mode,
        generation_mode=generation_mode,
        threshold_file=threshold_path,
        failed_files=failed_files,
        verification=verification,
        dry_run=dry_run,
    )
    if not dry_run:
        _atomic_write_json(report, stats_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute episode-local temporal-difference Advantage, calibrate or load "
            "task thresholds, and atomically update a LeRobot dataset."
        )
    )
    parser.add_argument("--data-path", required=True, help="LeRobot dataset root")
    parser.add_argument("--source-column", default="model_prediction")
    parser.add_argument("--lookahead", type=int, default=50)
    parser.add_argument(
        "--threshold-mode",
        choices=("auto", "fixed", "calibrate"),
        default="auto",
    )
    parser.add_argument("--threshold-file")
    parser.add_argument("--thresholds-json")
    parser.add_argument("--default-threshold", type=float)
    parser.add_argument("--percentile", type=float, default=30.0)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    strict_group = parser.add_mutually_exclusive_group()
    strict_group.add_argument("--strict", dest="strict", action="store_true")
    strict_group.add_argument("--no-strict", dest="strict", action="store_false")
    parser.set_defaults(strict=True)
    parser.add_argument("--report-path")
    parser.add_argument("--advantage-column", default="advantage")
    parser.add_argument("--indicator-column", default="advantage_indicator")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = process_dataset(
            args.data_path,
            source_column=args.source_column,
            lookahead=args.lookahead,
            threshold_mode=args.threshold_mode,
            threshold_file=args.threshold_file,
            thresholds_json=args.thresholds_json,
            default_threshold=args.default_threshold,
            percentile=args.percentile,
            recalibrate=args.recalibrate,
            dry_run=args.dry_run,
            strict=args.strict,
            report_path=args.report_path,
            advantage_column=args.advantage_column,
            indicator_column=args.indicator_column,
        )
    except Exception as exc:
        print(f"Advantage annotation failed: {exc}", file=sys.stderr)
        return 1

    global_stats = report["global"]
    print(
        "Advantage annotation complete: "
        f"{global_stats['episode_count']} episodes, "
        f"{global_stats['frame_count']} frames, "
        f"{len(report['tasks'])} tasks"
    )
    if args.dry_run:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

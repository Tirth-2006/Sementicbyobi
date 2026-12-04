"""Disk-backed question checkpoints for long-running feature extraction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


class QuestionCheckpoint:
    def __init__(
        self,
        path: Path,
        question_ids: list[str],
        run_config: dict[str, Any],
        resume: bool,
    ) -> None:
        self.path = path
        self.question_ids = question_ids
        identity = json.dumps(
            {"question_ids": question_ids, "run_config": run_config},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.fingerprint = hashlib.sha256(identity).hexdigest()
        self.completed: set[int] = set()
        self.resuming_existing_state = path.exists()

        if self.resuming_existing_state:
            if not resume:
                raise FileExistsError(
                    f"Checkpoint exists at {path}; pass --resume to continue"
                )
            with path.open(encoding="utf-8") as file:
                state = json.load(file)
            if not isinstance(state, dict):
                raise ValueError(f"Invalid checkpoint state in {path}")
            if state.get("fingerprint") != self.fingerprint:
                raise ValueError(
                    "Checkpoint inputs or settings do not match this run"
                )
            completed = state.get("completed_question_indices")
            if (
                not isinstance(completed, list)
                or any(type(index) is not int for index in completed)
                or len(set(completed)) != len(completed)
                or any(index < 0 or index >= len(question_ids) for index in completed)
            ):
                raise ValueError(f"Invalid checkpoint state in {path}")
            self.completed = set(completed)

    def is_completed(self, question_index: int) -> bool:
        return question_index in self.completed

    def mark_completed(self, question_index: int) -> None:
        if question_index < 0 or question_index >= len(self.question_ids):
            raise IndexError(f"Invalid question index: {question_index}")
        self.completed.add(question_index)
        self._write()

    def _write(self) -> None:
        state = {
            "fingerprint": self.fingerprint,
            "question_ids": self.question_ids,
            "completed_question_indices": sorted(self.completed),
        }
        temporary_path = self.path.with_name(self.path.name + ".tmp")
        temporary_path.write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )
        temporary_path.replace(self.path)


def open_memmap(
    path: Path,
    shape: tuple[int, ...],
    dtype: np.dtype[Any] | type,
    resume_existing_state: bool,
) -> np.memmap:
    if resume_existing_state:
        if not path.exists():
            raise FileNotFoundError(
                f"Checkpointed memory map is missing: {path}"
            )
        array = np.load(path, mmap_mode="r+", allow_pickle=False)
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise ValueError(
                f"Existing memory map {path} has shape/dtype "
                f"{array.shape}/{array.dtype}, expected {shape}/{np.dtype(dtype)}"
            )
        return array
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=dtype, shape=shape
    )


def mean_rows(
    array: np.ndarray,
    start: int,
    stop: int,
    chunk_size: int = 64,
) -> np.ndarray:
    if start < 0 or stop > array.shape[0] or start >= stop or chunk_size < 1:
        raise ValueError("Invalid row range or chunk size")
    total = np.zeros(array.shape[1:], dtype=np.float64)
    for offset in range(start, stop, chunk_size):
        chunk = np.asarray(
            array[offset : min(offset + chunk_size, stop)], dtype=np.float64
        )
        total += chunk.sum(axis=0, dtype=np.float64)
    return (total / (stop - start)).astype(np.float32)

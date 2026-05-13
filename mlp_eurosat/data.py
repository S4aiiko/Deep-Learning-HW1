from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from .utils import load_json, save_json


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class DatasetIndex:
    paths: list[Path]
    labels: np.ndarray
    class_names: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class SplitIndex:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class ManifestSplit:
    paths: list[Path]
    labels: np.ndarray


def build_index(data_root: str | Path) -> DatasetIndex:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    class_names = [path.name for path in class_dirs]
    paths: list[Path] = []
    labels: list[int] = []

    for label, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                paths.append(path)
                labels.append(label)

    if not paths:
        raise ValueError(f"No images found under {root}")
    return DatasetIndex(paths=paths, labels=np.asarray(labels, dtype=np.int64), class_names=class_names)


def stratified_split(
    index: DatasetIndex,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_per_class: int | None = None,
) -> SplitIndex:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in (0, 1).")
    if not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("val_ratio must be in (0, 1) and leave room for a test split.")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for label in range(index.num_classes):
        class_idx = np.where(index.labels == label)[0]
        rng.shuffle(class_idx)
        if max_per_class is not None:
            class_idx = class_idx[:max_per_class]

        count = class_idx.shape[0]
        if count < 3:
            train_end = count
            val_end = count
        else:
            train_end = min(count - 2, max(1, int(count * train_ratio)))
            val_count = max(1, int(count * val_ratio))
            val_end = min(count - 1, train_end + val_count)
        train_parts.append(class_idx[:train_end])
        val_parts.append(class_idx[train_end:val_end])
        test_parts.append(class_idx[val_end:])

    train = np.concatenate(train_parts)
    val = np.concatenate(val_parts)
    test = np.concatenate(test_parts)
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return SplitIndex(train=train, val=val, test=test)


def subset_from_indices(index: DatasetIndex, indices: np.ndarray) -> ManifestSplit:
    return ManifestSplit(paths=[index.paths[i] for i in indices], labels=index.labels[indices].copy())


def save_split_manifest(path: str | Path, index: DatasetIndex, split: SplitIndex) -> None:
    root = Path(path).parent
    payload = {
        "class_names": index.class_names,
        "splits": {},
    }
    for name, indices in {"train": split.train, "val": split.val, "test": split.test}.items():
        payload["splits"][name] = [
            {"path": str(index.paths[i].resolve()), "label": int(index.labels[i])}
            for i in indices
        ]
    root.mkdir(parents=True, exist_ok=True)
    save_json(path, payload)


def load_split_manifest(path: str | Path) -> tuple[list[str], dict[str, ManifestSplit]]:
    payload = load_json(path)
    splits: dict[str, ManifestSplit] = {}
    for name, items in payload["splits"].items():
        splits[name] = ManifestSplit(
            paths=[Path(item["path"]) for item in items],
            labels=np.asarray([item["label"] for item in items], dtype=np.int64),
        )
    return list(payload["class_names"]), splits


def load_image(path: str | Path, image_size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array


class ImageBatchLoader:
    def __init__(
        self,
        paths: list[Path],
        labels: np.ndarray,
        image_size: int,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> None:
        if len(paths) != labels.shape[0]:
            raise ValueError("paths and labels must have the same length.")
        self.paths = paths
        self.labels = labels
        self.image_size = image_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return int(np.ceil(len(self.paths) / self.batch_size))

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray, list[Path]]]:
        indices = np.arange(len(self.paths))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(indices)
        self._epoch += 1

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            batch_paths = [self.paths[int(i)] for i in batch_indices]
            images = np.stack([load_image(path, self.image_size) for path in batch_paths], axis=0)
            x = images.reshape(images.shape[0], -1).astype(np.float32)
            y = self.labels[batch_indices].astype(np.int64)
            yield x, y, batch_paths

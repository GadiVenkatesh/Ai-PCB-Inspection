#!/usr/bin/env python3
"""Prepare DeepPCB annotations and fine-tune a small Ultralytics YOLO detector.

DeepPCB is provided for research use. Review its terms before any commercial use.
"""
from __future__ import annotations

import argparse
import random
import shutil
import subprocess
from pathlib import Path

CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
DATASET_URL = "https://github.com/tangsanli5201/DeepPCB.git"


def parse_annotation(path: Path) -> list[str]:
    rows: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [v.strip() for v in line.replace(",", " ").split()]
        if len(values) != 5:
            continue
        x1, y1, x2, y2 = map(float, values[:4])
        source_class = int(values[4])
        if source_class not in range(1, 7):
            continue
        width, height = 640.0, 640.0
        x_center = ((x1 + x2) / 2) / width
        y_center = ((y1 + y2) / 2) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < box_width <= 1 and 0 < box_height <= 1):
            continue
        rows.append(
            f"{source_class - 1} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
    return rows


def read_pairs(dataset: Path, split_file: str) -> list[tuple[Path, Path]]:
    pairs = []
    for line in (dataset / "PCBData" / split_file).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        image_rel, label_rel = fields
        image = dataset / "PCBData" / image_rel
        label = dataset / "PCBData" / label_rel

        # DeepPCB split lists use the base image name (e.g. 20085000.jpg),
        # while the actual defective test image is stored as
        # 20085000_test.jpg. Resolve that canonical filename when needed.
        if not image.is_file():
            image = image.with_name(f"{image.stem}_test{image.suffix or '.jpg'}")

        if image.is_file() and label.is_file():
            pairs.append((image, label))
    if not pairs:
        raise RuntimeError(f"No image/annotation pairs found for {split_file}")
    return pairs


def materialize(pairs: list[tuple[Path, Path]], root: Path, split: str) -> int:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index, (image, annotation) in enumerate(pairs):
        name = f"{split}_{index:05d}"
        shutil.copy2(image, image_dir / f"{name}{image.suffix.lower()}")
        (label_dir / f"{name}.txt").write_text(
            "\n".join(parse_annotation(annotation)), encoding="utf-8"
        )
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/DeepPCB"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/pcb-yolo"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto", help="Ultralytics device: auto, cpu, 0, 0,1, etc.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-pairs", type=int, default=None,
                        help="Optional limit for quick smoke tests; not for evaluation.")
    parser.add_argument("--max-val-pairs", type=int, default=None,
                        help="Optional limit for quick smoke tests; not for evaluation.")
    parser.add_argument("--max-test-pairs", type=int, default=None,
                        help="Optional limit for quick smoke tests; not for evaluation.")
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    for name in ("max_train_pairs", "max_val_pairs", "max_test_pairs"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
    if not args.dataset_dir.exists():
        args.dataset_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", DATASET_URL, str(args.dataset_dir)],
            check=True,
        )

    pairs = read_pairs(args.dataset_dir, "trainval.txt")
    random.Random(args.seed).shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_fraction))
    val_pairs, train_pairs = pairs[:val_count], pairs[val_count:]
    if args.max_train_pairs is not None:
        train_pairs = train_pairs[:args.max_train_pairs]
    if args.max_val_pairs is not None:
        val_pairs = val_pairs[:args.max_val_pairs]

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    materialize(train_pairs, args.output_dir, "train")
    materialize(val_pairs, args.output_dir, "val")

    yaml_path = args.output_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {args.output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=None if args.device == "auto" else args.device,
        project="runs",
        name="pcb-defect-yolo",
        exist_ok=True,
        workers=args.workers,
        seed=args.seed,
    )
    # Ultralytics may prepend its configured runs_dir (often "runs/detect")
    # to project when the global settings are set to a task-specific path.
    candidates = [
        Path("runs/pcb-defect-yolo/weights/best.pt"),
        Path("runs/detect/runs/pcb-defect-yolo/weights/best.pt"),
    ]
    best = next((candidate for candidate in candidates if candidate.is_file()), None)
    if best is None:
        discovered = list(Path("runs").rglob("best.pt")) if Path("runs").exists() else []
        if len(discovered) == 1:
            best = discovered[0]
        else:
            raise FileNotFoundError(
                "Training finished but could not uniquely locate best.pt. "
                f"Discovered: {discovered}"
            )

    test_pairs = read_pairs(args.dataset_dir, "test.txt")
    if args.max_test_pairs is not None:
        test_pairs = test_pairs[:args.max_test_pairs]
    test_root = args.output_dir / "test"
    materialize(test_pairs, test_root, "test")
    test_yaml = args.output_dir / "test.yaml"
    # Ultralytics validates that every detection dataset YAML has train and val
    # keys, even when evaluating split="test". Keep path at the dataset root so
    # train, val, and test all resolve to existing directories.
    test_yaml.write_text(
        f"path: {args.output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: test/images/test\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )
    trained = YOLO(str(best))
    metrics = trained.val(data=str(test_yaml), split="test", imgsz=args.imgsz)
    print("TEST METRICS:", metrics.results_dict)
    print(f"BEST MODEL: {best.resolve()}")
    print(f"Copy {best} to backend/weights/best.pt for FastAPI inference.")


if __name__ == "__main__":
    main()

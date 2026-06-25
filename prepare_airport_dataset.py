import argparse
import os
import random

import numpy as np
from PIL import Image


def _thin_group(group_samples, frame_stride, max_per_group):
    if frame_stride > 1:
        group_samples = group_samples[::frame_stride]
    if max_per_group > 0 and len(group_samples) > max_per_group:
        positions = np.linspace(0, len(group_samples) - 1, max_per_group).round().astype(np.int64)
        group_samples = [group_samples[i] for i in positions]
    return group_samples


def _has_foreground(mask_path, num_classes):
    mask = np.asarray(Image.open(mask_path))
    values = np.unique(mask)
    return np.any((values > 0) & (values < num_classes))


def collect_samples(data_root, frame_stride, max_per_group, drop_empty, num_classes):
    samples = []
    raw_count = 0
    empty_count = 0
    for group in sorted(os.listdir(data_root)):
        origin_dir = os.path.join(data_root, group, "origin")
        mask_dir = os.path.join(data_root, group, "mask")
        if not os.path.isdir(origin_dir) or not os.path.isdir(mask_dir):
            continue
        group_samples = []
        for filename in sorted(os.listdir(origin_dir)):
            if not filename.lower().endswith(".jpg"):
                continue
            base = os.path.splitext(filename)[0]
            mask_path = os.path.join(mask_dir, base + ".png")
            if os.path.exists(mask_path):
                if drop_empty and not _has_foreground(mask_path, num_classes):
                    empty_count += 1
                    continue
                group_samples.append((group, base, mask_path))
        raw_count += len(group_samples)
        samples.extend(_thin_group(group_samples, frame_stride, max_per_group))
    return samples, raw_count, empty_count


def make_splits(samples, val_ratio, seed):
    groups = sorted({group for group, _, _ in samples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_count = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[:val_count])

    train_ids = []
    val_ids = []
    for group, base, _ in samples:
        image_id = "%s/%s" % (group, base)
        if group in val_groups:
            val_ids.append(image_id)
        else:
            train_ids.append(image_id)
    return train_ids, val_ids


def save_list(path, ids):
    with open(path, "w", encoding="utf-8") as f:
        for image_id in ids:
            f.write(image_id + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out_dir", default="airport")
    parser.add_argument("--num_classes", default=19, type=int, help="Total classes including background.")
    parser.add_argument("--val_ratio", default=0.2, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--smoke_per_split", default=8, type=int)
    parser.add_argument("--frame_stride", default=5, type=int,
                        help="Keep one frame every N frames inside each video directory.")
    parser.add_argument("--max_per_group", default=20, type=int,
                        help="Maximum sampled frames per video directory. Use 0 for no cap.")
    parser.add_argument("--keep_empty", action="store_true",
                        help="Keep images whose masks contain background only.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    samples, raw_count, empty_count = collect_samples(
        args.data_root, args.frame_stride, args.max_per_group, not args.keep_empty, args.num_classes)
    if not samples:
        raise FileNotFoundError("No airport samples found under %s" % os.path.abspath(args.data_root))

    train_ids, val_ids = make_splits(samples, args.val_ratio, args.seed)
    save_list(os.path.join(args.out_dir, "train.txt"), train_ids)
    save_list(os.path.join(args.out_dir, "val.txt"), val_ids)
    save_list(os.path.join(args.out_dir, "train_smoke.txt"), train_ids[: args.smoke_per_split])
    save_list(os.path.join(args.out_dir, "val_smoke.txt"), val_ids[: args.smoke_per_split])

    labels = {}
    max_label = 0
    for group, base, mask_path in samples:
        mask = np.asarray(Image.open(mask_path))
        values = np.unique(mask)
        values = values[(values > 0) & (values < args.num_classes)]
        max_label = max(max_label, int(values.max()) if values.size else 0)
        vec = np.zeros(args.num_classes - 1, dtype=np.float32)
        if values.size:
            vec[values.astype(np.int64) - 1] = 1.0
        labels["%s/%s" % (group, base)] = vec

    np.save(os.path.join(args.out_dir, "cls_labels.npy"), labels)
    print("raw_samples: %d sampled: %d dropped_empty: %d" % (raw_count, len(samples), empty_count))
    print("train: %d val: %d" % (len(train_ids), len(val_ids)))
    print("num_classes: %d max_mask_label: %d" % (args.num_classes, max_label))
    print("saved to", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()

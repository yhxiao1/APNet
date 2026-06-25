
import numpy as np
import os
import importlib
from PIL import Image


def _load_ids(args):
    list_path = args.val_list if args.chainer_eval_set == "val" else args.train_list
    ids = np.loadtxt(list_path, dtype=str)
    return np.atleast_1d(ids).tolist()


def _fast_hist(pred, label, num_classes):
    valid = (label >= 0) & (label < num_classes) & (pred >= 0) & (pred < num_classes)
    return np.bincount(
        num_classes * label[valid].astype(int) + pred[valid].astype(int),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)


def _parse_ignore_classes(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    value = str(value).strip()
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _summarize(confusion, ignore_classes=None):
    gtj = confusion.sum(axis=1)
    resj = confusion.sum(axis=0)
    gtjresj = np.diag(confusion)
    denominator = gtj + resj - gtjresj
    valid = denominator > 0
    for class_id in ignore_classes or []:
        if 0 <= class_id < confusion.shape[0]:
            valid[class_id] = False
    iou = np.full(confusion.shape[0], np.nan, dtype=np.float64)
    iou[valid] = gtjresj[valid] / denominator[valid]
    print("mIoU: %.6f" % np.nanmean(iou))


def _label_path(args, image_id):
    if args.gt_label_dir:
        return os.path.join(args.gt_label_dir, image_id + ".png")
    if getattr(args, "dataloader", "voc12.dataloader") == "airport.dataloader":
        dataloader = importlib.import_module(args.dataloader)
        return dataloader.get_mask_path(image_id, args.data_root)
    return os.path.join(args.data_root, "SegmentationClass", image_id + ".png")


def run(args):
    ignore_classes = _parse_ignore_classes(getattr(args, "ignore_eval_classes", None))
    confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    total = 0
    skipped = 0
    for id in _load_ids(args):
        cam_path = os.path.join(args.cam_out_dir, id + '.npy')
        label_path = _label_path(args, id)
        if not os.path.exists(cam_path) or not os.path.exists(label_path):
            skipped += 1
            continue

        cam_dict = np.load(cam_path, allow_pickle=True).item()
        cams = cam_dict['high_res']
        cams = np.pad(cams, ((1, 0), (0, 0), (0, 0)), mode='constant', constant_values=args.cam_eval_thres)
        keys = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
        cls_labels = np.argmax(cams, axis=0)
        cls_labels = keys[cls_labels]
        label = np.asarray(Image.open(label_path))
        if cls_labels.shape != label.shape:
            cls_labels = np.asarray(
                Image.fromarray(cls_labels.astype(np.uint8)).resize((label.shape[1], label.shape[0]), Image.NEAREST)
            )
        confusion += _fast_hist(cls_labels, label, args.num_classes)
        total += 1

    if total == 0:
        raise FileNotFoundError("No matching CAM predictions and VOC SegmentationClass labels were found for evaluation.")
    print("evaluated: %d, skipped: %d" % (total, skipped))
    _summarize(confusion, ignore_classes)

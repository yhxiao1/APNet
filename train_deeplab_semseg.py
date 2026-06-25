import argparse
import importlib
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet50


VOC_MEAN = (0.485, 0.456, 0.406)
VOC_STD = (0.229, 0.224, 0.225)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def load_ids(list_path):
    ids = np.loadtxt(list_path, dtype=str)
    return np.atleast_1d(ids).tolist()


def get_image_path(data_root, image_id, dataloader_name):
    if dataloader_name == "airport.dataloader":
        module = importlib.import_module(dataloader_name)
        return module.get_img_path(image_id, data_root)
    return os.path.join(data_root, "JPEGImages", image_id + ".jpg")


def get_gt_mask_path(data_root, image_id, dataloader_name):
    if dataloader_name == "airport.dataloader":
        module = importlib.import_module(dataloader_name)
        return module.get_mask_path(image_id, data_root)
    return os.path.join(data_root, "SegmentationClass", image_id + ".png")


def get_label_path(label_dir, image_id):
    return os.path.join(label_dir, image_id + ".png")


def normalize(img):
    img = np.asarray(img).astype(np.float32) / 255.0
    img = (img - np.asarray(VOC_MEAN, dtype=np.float32)) / np.asarray(VOC_STD, dtype=np.float32)
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def resize_pair(img, mask, size):
    img = img.resize((size[1], size[0]), Image.BICUBIC)
    mask = mask.resize((size[1], size[0]), Image.NEAREST)
    return img, mask


def random_crop_pair(img, mask, crop_size, ignore_index):
    w, h = img.size
    pad_w = max(crop_size - w, 0)
    pad_h = max(crop_size - h, 0)
    if pad_w or pad_h:
        img_pad = Image.new("RGB", (w + pad_w, h + pad_h), (0, 0, 0))
        mask_pad = Image.new("L", (w + pad_w, h + pad_h), ignore_index)
        img_pad.paste(img, (0, 0))
        mask_pad.paste(mask, (0, 0))
        img, mask = img_pad, mask_pad
        w, h = img.size

    left = random.randint(0, w - crop_size)
    top = random.randint(0, h - crop_size)
    box = (left, top, left + crop_size, top + crop_size)
    return img.crop(box), mask.crop(box)


class PseudoSegDataset(Dataset):
    def __init__(self, list_path, data_root, label_dir, dataloader_name, num_classes, crop_size=513, train=True,
                 scale_min=0.5, scale_max=1.5, ignore_index=255):
        self.data_root = data_root
        self.label_dir = label_dir
        self.dataloader_name = dataloader_name
        self.num_classes = num_classes
        self.crop_size = crop_size
        self.train = train
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.ignore_index = ignore_index

        ids = load_ids(list_path)
        self.ids = [
            image_id for image_id in ids
            if os.path.exists(get_image_path(data_root, image_id, dataloader_name))
            and os.path.exists(get_label_path(label_dir, image_id))
        ]
        if not self.ids:
            raise FileNotFoundError("No images with matching pseudo labels were found.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        img = Image.open(get_image_path(self.data_root, image_id, self.dataloader_name)).convert("RGB")
        mask = Image.open(get_label_path(self.label_dir, image_id))
        if img.size != mask.size:
            img = img.resize(mask.size, Image.BICUBIC)

        if self.train:
            scale = random.uniform(self.scale_min, self.scale_max)
            new_size = (max(1, int(round(img.size[1] * scale))), max(1, int(round(img.size[0] * scale))))
            img, mask = resize_pair(img, mask, new_size)

            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

            img, mask = random_crop_pair(img, mask, self.crop_size, self.ignore_index)

        img = normalize(img)
        mask = torch.from_numpy(np.asarray(mask).astype(np.int64))
        mask[mask == 123] = self.ignore_index
        mask[(mask < 0) | ((mask >= self.num_classes) & (mask != self.ignore_index))] = self.ignore_index
        return {"id": image_id, "img": img, "mask": mask}


class ValDataset(Dataset):
    def __init__(self, list_path, data_root, dataloader_name):
        self.data_root = data_root
        self.dataloader_name = dataloader_name
        ids = load_ids(list_path)
        self.ids = [
            image_id for image_id in ids
            if os.path.exists(get_image_path(data_root, image_id, dataloader_name))
            and os.path.exists(get_gt_mask_path(data_root, image_id, dataloader_name))
        ]
        if not self.ids:
            raise FileNotFoundError("No validation labels were found.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        img = Image.open(get_image_path(self.data_root, image_id, self.dataloader_name)).convert("RGB")
        mask = Image.open(get_gt_mask_path(self.data_root, image_id, self.dataloader_name))
        return {"id": image_id, "img": normalize(img), "mask": torch.from_numpy(np.asarray(mask).astype(np.int64))}


def build_model(num_classes, pretrained_seg=True, pretrained_backbone=True):
    try:
        if pretrained_seg and num_classes == 21:
            from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
            return deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        if pretrained_backbone:
            from torchvision.models import ResNet50_Weights
            return deeplabv3_resnet50(weights=None, weights_backbone=ResNet50_Weights.DEFAULT, num_classes=num_classes)
        return deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=num_classes)
    except TypeError:
        if pretrained_seg and num_classes == 21:
            return deeplabv3_resnet50(pretrained=True, progress=True)
        return deeplabv3_resnet50(pretrained=False, pretrained_backbone=pretrained_backbone, num_classes=num_classes)


def fast_hist(pred, label, num_classes):
    valid = (label >= 0) & (label < num_classes)
    return np.bincount(
        num_classes * label[valid].astype(np.int64) + pred[valid].astype(np.int64),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)


def compute_iou(confusion):
    gt = confusion.sum(axis=1)
    pred = confusion.sum(axis=0)
    correct = np.diag(confusion)
    denominator = gt + pred - correct
    valid = denominator > 0
    iou = np.full(confusion.shape[0], np.nan, dtype=np.float64)
    iou[valid] = correct[valid] / denominator[valid]
    return iou, float(np.nanmean(iou))


def parse_ignore_classes(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    value = str(value).strip()
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def apply_ignore_classes(iou, ignore_classes):
    iou = iou.copy()
    for class_id in ignore_classes:
        if 0 <= class_id < iou.shape[0]:
            iou[class_id] = np.nan
    return iou, float(np.nanmean(iou))


def freeze_batch_norm(model):
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


@torch.no_grad()
def validate(model, data_loader, device, num_classes, ignore_classes=None):
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pack in data_loader:
        img = pack["img"].to(device, non_blocking=True)
        label = pack["mask"].numpy()[0]
        out = model(img)["out"]
        out = F.interpolate(out, size=label.shape, mode="bilinear", align_corners=False)
        pred = torch.argmax(out, dim=1).cpu().numpy()[0]
        confusion += fast_hist(pred, label, num_classes)
    iou, miou = compute_iou(confusion)
    if ignore_classes:
        iou, miou = apply_ignore_classes(iou, ignore_classes)
    model.train()
    return iou, miou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc12_root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "VOCdevkit", "VOC2012"))
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--dataloader", default="voc12.dataloader")
    parser.add_argument("--num_classes", default=21, type=int)
    parser.add_argument("--train_list", default="voc12/train.txt")
    parser.add_argument("--val_list", default="voc12/val.txt")
    parser.add_argument("--label_dir", default="result/sem_seg")
    parser.add_argument("--snapshot_dir", default="sess")
    parser.add_argument("--snapshot_name", default="deeplabv3_semseg.pth")
    parser.add_argument("--pretrained_seg", default=True, type=str2bool)
    parser.add_argument("--pretrained_backbone", default=True, type=str2bool)
    parser.add_argument("--crop_size", default=513, type=int)
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--amp", default=False, type=str2bool)
    parser.add_argument("--freeze_bn", default=True, type=str2bool)
    parser.add_argument("--clip_grad", default=5.0, type=float)
    parser.add_argument("--eval_interval", default=1, type=int)
    parser.add_argument("--ignore_eval_classes", default="", type=str,
                        help="Comma-separated class ids to exclude from validation mIoU.")
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = args.voc12_root

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    os.makedirs(args.snapshot_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ignore_classes = parse_ignore_classes(args.ignore_eval_classes)

    train_dataset = PseudoSegDataset(args.train_list, args.data_root, args.label_dir,
                                     args.dataloader, args.num_classes, crop_size=args.crop_size, train=True)
    val_dataset = ValDataset(args.val_list, args.data_root, args.dataloader)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=max(args.num_workers // 2, 1), pin_memory=True)

    model = build_model(args.num_classes, args.pretrained_seg, args.pretrained_backbone).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    max_step = max(len(train_loader) * args.epochs, 1)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_miou = -1.0
    global_step = 0
    print("train images: %d, val images: %d" % (len(train_dataset), len(val_dataset)))

    for epoch in range(args.epochs):
        model.train()
        if args.freeze_bn:
            freeze_batch_norm(model)
        loss_meter = []
        start = time.time()
        for step, pack in enumerate(train_loader):
            lr_mult = (1 - global_step / max_step) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_mult

            img = pack["img"].to(device, non_blocking=True)
            mask = pack["mask"].to(device, non_blocking=True)
            if torch.sum(mask != 255).item() == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                out = model(img)["out"]
                loss = F.cross_entropy(out, mask, ignore_index=255)
            if not torch.isfinite(loss):
                print("skip non-finite loss at epoch:%03d step:%04d" % (epoch + 1, step), flush=True)
                continue
            scaler.scale(loss).backward()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()

            loss_meter.append(loss.item())
            global_step += 1
            if step % 20 == 0:
                print("epoch:%03d/%03d step:%04d/%04d loss:%.4f lr:%.6f" %
                      (epoch + 1, args.epochs, step, len(train_loader), np.mean(loss_meter), optimizer.param_groups[0]["lr"]),
                      flush=True)
                loss_meter = []

        if (epoch + 1) % args.eval_interval == 0:
            iou, miou = validate(model, val_loader, device, args.num_classes, ignore_classes)
            print("epoch:%03d val_miou:%.6f time:%ds" %
                  (epoch + 1, miou, int(time.time() - start)), flush=True)
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "miou": miou, "args": vars(args)},
                       os.path.join(args.snapshot_dir, "latest_" + args.snapshot_name))
            if miou > best_miou:
                best_miou = miou
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "miou": miou, "args": vars(args)},
                           os.path.join(args.snapshot_dir, "best_" + args.snapshot_name))
                print("saved best checkpoint: %.6f" % best_miou, flush=True)

    print("best val_miou: %.6f" % best_miou)


if __name__ == "__main__":
    main()

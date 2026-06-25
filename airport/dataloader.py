import os
import sys

import imageio
import numpy as np
import torch
from torch.utils.data import Dataset


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "misc"))

import imutils

IGNORE = 255


class TorchvisionNormalize:
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = mean
        self.std = std

    def __call__(self, img):
        imgarr = np.asarray(img)
        proc_img = np.empty_like(imgarr, np.float32)
        proc_img[..., 0] = (imgarr[..., 0] / 255.0 - self.mean[0]) / self.std[0]
        proc_img[..., 1] = (imgarr[..., 1] / 255.0 - self.mean[1]) / self.std[1]
        proc_img[..., 2] = (imgarr[..., 2] / 255.0 - self.mean[2]) / self.std[2]
        return proc_img


def load_img_name_list(dataset_path):
    img_name_list = np.loadtxt(dataset_path, dtype=str)
    return np.atleast_1d(img_name_list)


def decode_int_filename(img_name):
    return str(img_name)


def _split_name(img_name):
    parts = str(img_name).replace("\\", "/").split("/")
    if len(parts) == 2:
        return parts[0], parts[1]
    prefix = parts[-1].split("_", 1)[0]
    return prefix, parts[-1]


def get_img_path(img_name, data_root):
    group, base = _split_name(img_name)
    return os.path.join(data_root, group, "origin", base + ".jpg")


def get_mask_path(img_name, data_root):
    group, base = _split_name(img_name)
    return os.path.join(data_root, group, "mask", base + ".png")


def resize_long(img, target_long, order):
    h, w = img.shape[:2]
    if max(h, w) == target_long:
        return img
    scale = float(target_long) / max(h, w)
    return imutils.pil_rescale(img, scale, order)


def load_image_label_list_from_npy(img_name_list, labels_path=None):
    if labels_path is None:
        labels_path = os.path.join(ROOT_DIR, "airport", "cls_labels.npy")
    cls_labels_dict = np.load(labels_path, allow_pickle=True).item()
    return np.array([cls_labels_dict[str(img_name)] for img_name in img_name_list])


class GetAffinityLabelFromIndices:
    def __init__(self, indices_from, indices_to):
        self.indices_from = indices_from
        self.indices_to = indices_to

    def __call__(self, segm_map):
        segm_map_flat = np.reshape(segm_map, -1)
        segm_label_from = np.expand_dims(segm_map_flat[self.indices_from], axis=0)
        segm_label_to = segm_map_flat[self.indices_to]

        valid_label = np.logical_and(segm_label_from != IGNORE, segm_label_to != IGNORE)
        equal_label = np.equal(segm_label_from, segm_label_to)

        pos_affinity_label = np.logical_and(equal_label, valid_label)
        bg_pos_affinity_label = np.logical_and(pos_affinity_label, np.equal(segm_label_from, 0)).astype(np.float32)
        fg_pos_affinity_label = np.logical_and(pos_affinity_label, np.greater(segm_label_from, 0)).astype(np.float32)
        neg_affinity_label = np.logical_and(np.logical_not(equal_label), valid_label).astype(np.float32)

        return (
            torch.from_numpy(bg_pos_affinity_label),
            torch.from_numpy(fg_pos_affinity_label),
            torch.from_numpy(neg_affinity_label),
        )


class AirportImageDataset(Dataset):
    def __init__(
        self,
        img_name_list_path,
        data_root,
        resize_long=None,
        rescale=None,
        img_normal=TorchvisionNormalize(),
        hor_flip=False,
        crop_size=None,
        crop_method=None,
        to_torch=True,
    ):
        self.img_name_list = load_img_name_list(img_name_list_path)
        self.data_root = data_root
        self.resize_long = resize_long
        self.rescale = rescale
        self.crop_size = crop_size
        self.img_normal = img_normal
        self.hor_flip = hor_flip
        self.crop_method = crop_method
        self.to_torch = to_torch

    def __len__(self):
        return len(self.img_name_list)

    def __getitem__(self, idx):
        name = str(self.img_name_list[idx])
        img = np.asarray(imageio.imread(get_img_path(name, self.data_root)))

        if isinstance(self.resize_long, tuple):
            img = imutils.random_resize_long(img, self.resize_long[0], self.resize_long[1])
        elif self.resize_long:
            img = resize_long(img, self.resize_long, 3)
        if self.rescale:
            img = imutils.random_scale(img, scale_range=self.rescale, order=3)
        if self.img_normal:
            img = self.img_normal(img)
        if self.hor_flip:
            img = imutils.random_lr_flip(img)
        if self.crop_size:
            if self.crop_method == "random":
                img = imutils.random_crop(img, self.crop_size, 0)
            else:
                img = imutils.top_left_crop(img, self.crop_size, 0)
        if self.to_torch:
            img = imutils.HWC_to_CHW(img)

        return {"name": name, "img": img}


class AirportClassificationDataset(AirportImageDataset):
    def __init__(
        self,
        img_name_list_path,
        data_root,
        resize_long=None,
        rescale=None,
        img_normal=TorchvisionNormalize(),
        hor_flip=False,
        crop_size=None,
        crop_method=None,
        labels_path=None,
    ):
        super().__init__(
            img_name_list_path,
            data_root,
            resize_long,
            rescale,
            img_normal,
            hor_flip,
            crop_size,
            crop_method,
        )
        self.label_list = load_image_label_list_from_npy(self.img_name_list, labels_path)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out["label"] = torch.from_numpy(self.label_list[idx])
        return out


class AirportClassificationDatasetMSF(AirportClassificationDataset):
    def __init__(
        self,
        img_name_list_path,
        data_root,
        img_normal=TorchvisionNormalize(),
        scales=(1.0,),
        labels_path=None,
        resize_long=None,
    ):
        self.scales = scales
        super().__init__(img_name_list_path, data_root, img_normal=img_normal, labels_path=labels_path)
        self.scales = scales
        self.resize_long = resize_long

    def __getitem__(self, idx):
        name = str(self.img_name_list[idx])
        img = imageio.imread(get_img_path(name, self.data_root))
        if self.resize_long:
            img = resize_long(img, self.resize_long, 3)

        ms_img_list = []
        for scale in self.scales:
            if scale == 1:
                scaled_img = img
            else:
                scaled_img = imutils.pil_rescale(img, scale, order=3)
            scaled_img = self.img_normal(scaled_img)
            scaled_img = imutils.HWC_to_CHW(scaled_img)
            ms_img_list.append(np.stack([scaled_img, np.flip(scaled_img, -1)], axis=0))
        if len(self.scales) == 1:
            ms_img_list = ms_img_list[0]

        return {
            "name": name,
            "img": ms_img_list,
            "size": (img.shape[0], img.shape[1]),
            "label": torch.from_numpy(self.label_list[idx]),
        }


class AirportSegmentationDataset(Dataset):
    def __init__(
        self,
        img_name_list_path,
        label_dir,
        crop_size,
        data_root,
        rescale=None,
        img_normal=TorchvisionNormalize(),
        hor_flip=False,
        crop_method="random",
        resize_long=None,
    ):
        self.img_name_list = load_img_name_list(img_name_list_path)
        self.data_root = data_root
        self.label_dir = label_dir
        self.resize_long = resize_long
        self.rescale = rescale
        self.crop_size = crop_size
        self.img_normal = img_normal
        self.hor_flip = hor_flip
        self.crop_method = crop_method

    def __len__(self):
        return len(self.img_name_list)

    def _label_path(self, name):
        nested = os.path.join(self.label_dir, name + ".png")
        if os.path.exists(nested):
            return nested
        return get_mask_path(name, self.data_root)

    def __getitem__(self, idx):
        name = str(self.img_name_list[idx])
        img = imageio.imread(get_img_path(name, self.data_root))
        label = imageio.imread(self._label_path(name))
        img = np.asarray(img)

        if self.resize_long:
            img = resize_long(img, self.resize_long, 3)
        if label.shape[:2] != img.shape[:2]:
            label = imutils.pil_resize(label, img.shape[:2], 0)

        if self.rescale:
            img, label = imutils.random_scale((img, label), scale_range=self.rescale, order=(3, 0))
        if self.img_normal:
            img = self.img_normal(img)
        if self.hor_flip:
            img, label = imutils.random_lr_flip((img, label))
        if self.crop_method == "random":
            img, label = imutils.random_crop((img, label), self.crop_size, (0, IGNORE))
        else:
            img = imutils.top_left_crop(img, self.crop_size, 0)
            label = imutils.top_left_crop(label, self.crop_size, IGNORE)

        return {"name": name, "img": imutils.HWC_to_CHW(img), "label": label}


class AirportAffinityDataset(AirportSegmentationDataset):
    def __init__(
        self,
        img_name_list_path,
        label_dir,
        crop_size,
        data_root,
        indices_from,
        indices_to,
        rescale=None,
        img_normal=TorchvisionNormalize(),
        hor_flip=False,
        crop_method=None,
        resize_long=None,
    ):
        super().__init__(
            img_name_list_path, label_dir, crop_size, data_root, rescale, img_normal, hor_flip, crop_method, resize_long)
        self.extract_aff_lab_func = GetAffinityLabelFromIndices(indices_from, indices_to)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        reduced_label = imutils.pil_rescale(out["label"], 0.25, 0)
        out["aff_bg_pos_label"], out["aff_fg_pos_label"], out["aff_neg_label"] = self.extract_aff_lab_func(reduced_label)
        return out


VOC12ImageDataset = AirportImageDataset
VOC12ClassificationDataset = AirportClassificationDataset
VOC12ClassificationDatasetMSF = AirportClassificationDatasetMSF
VOC12SegmentationDataset = AirportSegmentationDataset
VOC12AffinityDataset = AirportAffinityDataset

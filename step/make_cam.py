import torch
from torch import multiprocessing, cuda
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.backends import cudnn

import numpy as np
import importlib
import os

import dataloader
import torchutils, imutils

cudnn.enabled = True

def _size_tuple(size):
    if isinstance(size, (list, tuple)) and len(size) == 2:
        h = size[0][0].item() if hasattr(size[0], "__len__") else size[0]
        w = size[1][0].item() if hasattr(size[1], "__len__") else size[1]
        return int(h), int(w)
    return int(size[0]), int(size[1])


def _work(process_id, model, dataset, args):

    databin = dataset[process_id]
    n_gpus = torch.cuda.device_count()
    data_loader = DataLoader(databin, shuffle=False, num_workers=args.num_workers // n_gpus, pin_memory=False)

    with torch.no_grad(), cuda.device(process_id):

        model.cuda()

        for iter, pack in enumerate(data_loader):

            img_name = pack['name'][0]
            label = pack['label'][0]
            size = _size_tuple(pack['size'])

            strided_size = imutils.get_strided_size(size, 4)
            strided_up_size = imutils.get_strided_up_size(size, 16)

            outputs = [model(img[0].cuda(non_blocking=True))
                       for img in pack['img']]

            strided_cam = torch.sum(torch.stack(
                [F.interpolate(torch.unsqueeze(o, 0), strided_size, mode='bilinear', align_corners=False)[0] for o
                 in outputs]), 0)

            highres_cam = [F.interpolate(torch.unsqueeze(o, 1), strided_up_size,
                                         mode='bilinear', align_corners=False) for o in outputs]
            highres_cam = torch.sum(torch.stack(highres_cam, 0), 0)[:, 0, :size[0], :size[1]]

            valid_cat = torch.nonzero(label)[:, 0]

            strided_cam = strided_cam[valid_cat]
            strided_cam /= F.adaptive_max_pool2d(strided_cam, (1, 1)) + 1e-5

            highres_cam = highres_cam[valid_cat]
            highres_cam /= F.adaptive_max_pool2d(highres_cam, (1, 1)) + 1e-5

            # save cams
            out_path = os.path.join(args.cam_out_dir, img_name + '.npy')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            np.save(out_path,
                    {"keys": valid_cat, "cam": strided_cam.cpu(), "high_res": highres_cam.cpu().numpy()})

            progress_step = max(len(databin) // 20, 1)
            if process_id == n_gpus - 1 and iter % progress_step == 0:
                print("%d " % ((5 * iter + 1) // progress_step), end='')


def run(args):
    global dataloader
    dataloader = importlib.import_module(getattr(args, "dataloader", "voc12.dataloader"))

    model = getattr(importlib.import_module(args.cam_network), 'CAM')(num_classes=args.num_classes - 1)
    model.load_state_dict(torch.load(args.cam_weights_name + '.pth'), strict=True)
    model.eval()

    n_gpus = torch.cuda.device_count()

    try:
        dataset = dataloader.VOC12ClassificationDatasetMSF(
            args.train_list, args.data_root, scales=args.cam_scales, labels_path=args.cls_labels_path,
            resize_long=args.infer_resize_long)
    except TypeError:
        dataset = dataloader.VOC12ClassificationDatasetMSF(
            args.train_list, args.data_root, scales=args.cam_scales)
    dataset = torchutils.split_dataset(dataset, n_gpus)

    print('[ ', end='')
    multiprocessing.spawn(_work, nprocs=n_gpus, args=(model, dataset, args), join=True)
    print(']')

    torch.cuda.empty_cache()

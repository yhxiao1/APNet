import torch
from torch import multiprocessing, cuda
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.backends import cudnn

import numpy as np
import importlib
import os
import imageio

from misc import torchutils, indexing

cudnn.enabled = True

def _size_tuple(size):
    if isinstance(size, (list, tuple)) and len(size) == 2:
        h = size[0][0].item() if hasattr(size[0], "__len__") else size[0]
        w = size[1][0].item() if hasattr(size[1], "__len__") else size[1]
        return int(h), int(w)
    return int(size[0]), int(size[1])


def _resize_for_random_walk(cams, edge, max_size):
    if not max_size or max_size <= 0:
        return cams, edge
    height, width = cams.shape[-2:]
    long_side = max(height, width)
    if long_side <= max_size:
        return cams, edge
    scale = float(max_size) / float(long_side)
    target_size = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
    cams = F.interpolate(cams.unsqueeze(0), size=target_size, mode='bilinear', align_corners=False)[0]
    edge = F.interpolate(edge.unsqueeze(0), size=target_size, mode='bilinear', align_corners=False)[0]
    return cams, edge


def _work(process_id, model, dataset, args, dataloader_name):
    dataloader = importlib.import_module(dataloader_name)

    n_gpus = torch.cuda.device_count()
    databin = dataset[process_id]
    data_loader = DataLoader(databin,
                             shuffle=False, num_workers=args.num_workers // n_gpus, pin_memory=False)

    with torch.no_grad(), cuda.device(process_id):

        model.cuda()

        for iter, pack in enumerate(data_loader):
            img_name = dataloader.decode_int_filename(pack['name'][0])
            orig_img_size = _size_tuple(pack['size'])

            edge, dp = model(pack['img'][0].cuda(non_blocking=True))

            cam_dict = np.load(args.cam_out_dir + '/' + img_name + '.npy', allow_pickle=True).item()

            cams = cam_dict['cam']
            keys = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
            out_path = os.path.join(args.sem_seg_out_dir, img_name + '.png')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            if cams.shape[0] == 0:
                imageio.imsave(out_path, np.zeros(orig_img_size, dtype=np.uint8))
                continue

            cam_downsized_values = cams.cuda()
            if edge.shape[-2:] != cam_downsized_values.shape[-2:]:
                edge = F.interpolate(
                    edge.unsqueeze(0),
                    size=cam_downsized_values.shape[-2:],
                    mode='bilinear',
                    align_corners=False,
                )[0]
            cam_downsized_values, edge = _resize_for_random_walk(
                cam_downsized_values, edge, getattr(args, "rw_max_size", 128))

            rw = indexing.propagate_to_edge(cam_downsized_values, edge, beta=args.beta, exp_times=args.exp_times, radius=5)

            rw_up = F.interpolate(rw, size=orig_img_size, mode='bilinear', align_corners=False)[:, 0]
            rw_up = rw_up / torch.max(rw_up)

            rw_up_bg = F.pad(rw_up, (0, 0, 0, 0, 1, 0), value=args.sem_seg_bg_thres)
            rw_pred = torch.argmax(rw_up_bg, dim=0).cpu().numpy()

            rw_pred = keys[rw_pred]

            imageio.imsave(out_path, rw_pred.astype(np.uint8))

            progress_step = max(len(databin) // 20, 1)
            if process_id == n_gpus - 1 and iter % progress_step == 0:
                print("%d " % ((5*iter+1)//progress_step), end='')


def run(args):
    dataloader = importlib.import_module(getattr(args, "dataloader", "voc12.dataloader"))
    crop_size = args.infer_resize_long if args.infer_resize_long else args.irn_crop_size
    model = getattr(importlib.import_module(args.irn_network), 'EdgeDisplacement')(crop_size=crop_size)
    model.load_state_dict(torch.load(args.irn_weights_name), strict=False)
    model.eval()

    n_gpus = torch.cuda.device_count()

    try:
        dataset = dataloader.VOC12ClassificationDatasetMSF(
            args.infer_list, args.data_root, scales=(1.0,), labels_path=args.cls_labels_path,
            resize_long=args.infer_resize_long)
    except TypeError:
        dataset = dataloader.VOC12ClassificationDatasetMSF(args.infer_list, args.data_root, scales=(1.0,))
    dataset = torchutils.split_dataset(dataset, n_gpus)

    print("[", end='')
    multiprocessing.spawn(_work, nprocs=n_gpus, args=(model, dataset, args, getattr(args, "dataloader", "voc12.dataloader")), join=True)
    print("]")

    torch.cuda.empty_cache()

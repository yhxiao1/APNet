
import os
import numpy as np
import imageio
import importlib

from torch import multiprocessing
from torch.utils.data import DataLoader

import dataloader
import torchutils, imutils
def colormap(label):
    colormap1 = np.array([
        [0, 0, 0],      # 背景
        [255, 0, 0],    # 类别1：红色
        [0, 255, 0],    # 类别2：绿色
        [0, 0, 255],    # 类别3：蓝色
        [255, 255, 0],  # 类别4：黄色
        [255, 0, 255],  # 类别5：品红
        [0, 255, 255],  # 类别6：青色
        [128, 0, 0],    # 类别7：深红
        [0, 128, 0],    # 类别8：深绿
        [0, 0, 128],    # 类别9：深蓝
        [128, 128, 0],  # 类别10：深黄
        [128, 0, 128],  # 类别11：深品红
        [0, 128, 128],  # 类别12：深青
        [192, 192, 192],# 类别13：银色
        [128, 128, 128],# 类别14：灰色
        [128, 128, 128],# 类别15：灰色
        [128, 128, 128],# 类别16：灰色
        [128, 128, 128],# 类别17：灰色
        [128, 128, 128],# 类别18：灰色
        [128, 128, 128],# 类别19：灰色
        [128, 128, 128],# 类别20：灰色
        [128, 128, 128],# 类别21：灰色
    ])
    return colormap1[label]

def _work(process_id, infer_dataset, args, dataloader_name):
    local_dataloader = importlib.import_module(dataloader_name)

    databin = infer_dataset[process_id]
    infer_data_loader = DataLoader(databin, shuffle=False, num_workers=0, pin_memory=False)

    for iter, pack in enumerate(infer_data_loader):
        img_name = local_dataloader.decode_int_filename(pack['name'][0])
        img = pack['img'][0].numpy()
        cam_dict = np.load(os.path.join(args.cam_out_dir, img_name + '.npy'), allow_pickle=True).item()

        cams = cam_dict['high_res']

        keys = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
        out_path = os.path.join(args.ir_label_out_dir, img_name + '.png')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if cams.shape[0] == 0 or keys.shape[0] <= 1:
            imageio.imwrite(out_path, np.full(img.shape[:2], 123, dtype=np.uint8))
            continue

        # 1. find confident fg & bg
        fg_conf_cam = np.pad(cams, ((1, 0), (0, 0), (0, 0)), mode='constant', constant_values=args.conf_fg_thres)
        fg_conf_cam = np.argmax(fg_conf_cam, axis=0)

        pred = imutils.crf_inference_label(img, fg_conf_cam, n_labels=keys.shape[0])
        fg_conf = keys[pred]

        bg_conf_cam = np.pad(cams, ((1, 0), (0, 0), (0, 0)), mode='constant', constant_values=args.conf_bg_thres)
        bg_conf_cam = np.argmax(bg_conf_cam, axis=0)

        pred = imutils.crf_inference_label(img, bg_conf_cam, n_labels=keys.shape[0])

        bg_conf = keys[pred]


        # 2. combine confident fg & bg
        conf = fg_conf.copy()
        conf[fg_conf == 0] = 255
        conf[bg_conf == 0] = 123

        imageio.imwrite(out_path, conf.astype(np.uint8))

        progress_step = max(len(databin) // 20, 1)
        if process_id == args.num_workers - 1 and iter % progress_step == 0:
            print("%d " % ((5 * iter + 1) // progress_step), end='')

def run(args):
    global dataloader
    dataloader = importlib.import_module(getattr(args, "dataloader", "voc12.dataloader"))
    dataset = dataloader.VOC12ImageDataset(
        args.train_list, args.data_root, resize_long=args.infer_resize_long, img_normal=None, to_torch=False)
    dataset = torchutils.split_dataset(dataset, args.num_workers)

    print('[ ', end='')
    multiprocessing.spawn(_work, nprocs=args.num_workers,
                          args=(dataset, args, getattr(args, "dataloader", "voc12.dataloader")), join=True)
    print(']')

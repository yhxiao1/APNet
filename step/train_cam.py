
import torch
from torch.backends import cudnn
cudnn.enabled = True
from torch.utils.data import DataLoader
import torch.nn.functional as F

import importlib
import numpy as np

import pyutils, torchutils
from shape_prior import crop_cam_to_shape, load_shape_checkpoint, prototype_loss


def _get_dataloader(args):
    return importlib.import_module(getattr(args, "dataloader", "voc12.dataloader"))


def _classification_dataset(module, args, list_path, **kwargs):
    try:
        return module.VOC12ClassificationDataset(
            list_path, args.data_root, labels_path=args.cls_labels_path, **kwargs)
    except TypeError:
        return module.VOC12ClassificationDataset(list_path, args.data_root, **kwargs)


def _make_pos_weight(dataset, max_weight=20.0):
    label_list = getattr(dataset, "label_list", None)
    if label_list is None:
        return None

    labels = np.asarray(label_list, dtype=np.float32)
    pos_count = labels.sum(axis=0)
    neg_count = labels.shape[0] - pos_count
    pos_weight = neg_count / np.maximum(pos_count, 1.0)
    pos_weight = np.clip(pos_weight, 1.0, max_weight).astype(np.float32)
    print("cam pos_weight:", np.array2string(pos_weight, precision=3), flush=True)
    return torch.from_numpy(pos_weight).cuda()


def _cam_classification_loss(logits, label, pos_weight):
    if pos_weight is None:
        return F.multilabel_soft_margin_loss(logits, label)
    return F.binary_cross_entropy_with_logits(logits, label, pos_weight=pos_weight)


def _load_shape_prior(args):
    shape_prior_path = getattr(args, "shape_prior_path", "")
    shape_loss_weight = float(getattr(args, "shape_loss_weight", 0.0))
    if not shape_prior_path or shape_loss_weight <= 0:
        return None
    encoder, prototypes, image_size = load_shape_checkpoint(shape_prior_path, torch.device("cuda"))
    print("loaded shape prior: %s prototypes:%d image_size:%d weight:%.4f" %
          (shape_prior_path, prototypes.shape[0], image_size, shape_loss_weight), flush=True)
    return {
        "encoder": encoder,
        "prototypes": prototypes,
        "image_size": image_size,
        "class_id": int(getattr(args, "shape_class_id", 16)),
        "weight": shape_loss_weight,
        "warmup": int(getattr(args, "shape_loss_warmup_steps", 0)),
        "threshold": float(getattr(args, "shape_cam_crop_threshold", 0.2)),
    }


def _shape_loss_from_cam(cam, label, shape_prior, global_step):
    if shape_prior is None or global_step < shape_prior["warmup"]:
        return None
    class_index = shape_prior["class_id"] - 1
    if class_index < 0 or class_index >= label.shape[1]:
        return None
    keep = label[:, class_index] > 0.5
    if torch.sum(keep).item() == 0:
        return None
    plane_cam = cam[keep, class_index]
    shape_masks = crop_cam_to_shape(
        plane_cam, image_size=shape_prior["image_size"], threshold=shape_prior["threshold"])
    features = shape_prior["encoder"](shape_masks)
    return prototype_loss(features, shape_prior["prototypes"])


def validate(model, data_loader, pos_weight=None):
    print('validating ... ', flush=True, end='')

    val_loss_meter = pyutils.AverageMeter('loss1', 'loss2')

    model.eval()

    with torch.no_grad():
        for pack in data_loader:
            img = pack['img']

            label = pack['label'].cuda(non_blocking=True)

            x = model(img)
            loss1 = _cam_classification_loss(x, label, pos_weight)

            val_loss_meter.add({'loss1': loss1.item()})

    model.train()

    print('loss: %.4f' % (val_loss_meter.pop('loss1')))

    return


def run(args):

    dataset_module = _get_dataloader(args)
    model = getattr(importlib.import_module(args.cam_network), 'Net')(num_classes=args.num_classes - 1)
    shape_prior = _load_shape_prior(args)


    train_dataset = _classification_dataset(dataset_module, args, args.train_list,
                                            resize_long=(320, 640), hor_flip=True,
                                            crop_size=512, crop_method="random")
    train_data_loader = DataLoader(train_dataset, batch_size=args.cam_batch_size,
                                   shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    max_step = (len(train_dataset) // args.cam_batch_size) * args.cam_num_epoches
    print(len(train_dataset),args.cam_batch_size,max_step)
    pos_weight = _make_pos_weight(train_dataset) if getattr(args, "cam_use_pos_weight", False) else None
    if pos_weight is None:
        print("cam pos_weight: disabled", flush=True)
    val_dataset = _classification_dataset(dataset_module, args, args.val_list, crop_size=512)
    val_data_loader = DataLoader(val_dataset, batch_size=args.cam_batch_size,
                                 shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    param_groups = model.trainable_parameters()
    optimizer = torchutils.PolyOptimizer([
        {'params': param_groups[0], 'lr': args.cam_learning_rate, 'weight_decay': args.cam_weight_decay},
        {'params': param_groups[1], 'lr': 10*args.cam_learning_rate, 'weight_decay': args.cam_weight_decay},
    ], lr=args.cam_learning_rate, weight_decay=args.cam_weight_decay, max_step=max_step)

    model = torch.nn.DataParallel(model).cuda()
    model.train()

    avg_meter = pyutils.AverageMeter()

    timer = pyutils.Timer()

    for ep in range(args.cam_num_epoches):

        print('Epoch %d/%d' % (ep+1, args.cam_num_epoches))

        for step, pack in enumerate(train_data_loader):

            img = pack['img']
            label = pack['label'].cuda(non_blocking=True)

            if shape_prior is None:
                x = model(img)
                loss_cls = _cam_classification_loss(x, label, pos_weight)
                loss_shape = None
            else:
                x, cam = model(img, return_cam=True)
                loss_cls = _cam_classification_loss(x, label, pos_weight)
                loss_shape = _shape_loss_from_cam(cam, label, shape_prior, optimizer.global_step)

            loss = loss_cls
            if loss_shape is not None:
                loss = loss + shape_prior["weight"] * loss_shape

            avg_meter.add({'loss1': loss_cls.item()})
            if loss_shape is not None:
                avg_meter.add({'loss2': loss_shape.item()})

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (optimizer.global_step-1)%100 == 0:
                timer.update_progress(optimizer.global_step / max_step)

                msg = ['step:%5d/%5d' % (optimizer.global_step - 1, max_step),
                      'loss:%.4f' % (avg_meter.pop('loss1'))]
                if shape_prior is not None:
                    try:
                        msg.append('shape:%.4f' % (avg_meter.pop('loss2')))
                    except (KeyError, ZeroDivisionError):
                        msg.append('shape:n/a')
                print(*msg,
                      'imps:%.1f' % ((step + 1) * args.cam_batch_size / timer.get_stage_elapsed()),
                      'lr: %.4f' % (optimizer.param_groups[0]['lr']),
                      'etc:%s' % (timer.str_estimated_complete()), flush=True)

        else:
            validate(model, val_data_loader, pos_weight)
            timer.reset_stage()

    torch.save(model.module.state_dict(), args.cam_weights_name + '.pth')
    torch.cuda.empty_cache()

import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class ShapeEncoder(nn.Module):
    def __init__(self, latent_dim=32):
        super(ShapeEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, latent_dim)

    def forward(self, x):
        x = self.net(x).flatten(1)
        return F.normalize(self.fc(x), dim=1)


class ShapeAutoEncoder(nn.Module):
    def __init__(self, latent_dim=32, image_size=128):
        super(ShapeAutoEncoder, self).__init__()
        self.image_size = image_size
        self.encoder = ShapeEncoder(latent_dim)
        self.decoder_fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, x):
        z = self.encoder(x)
        y = self.decoder_fc(z).view(-1, 128, 8, 8)
        y = self.decoder(y)
        if y.shape[-1] != self.image_size:
            y = F.interpolate(y, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return y, z


def load_shape_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device)
    latent_dim = int(checkpoint.get("latent_dim", 32))
    encoder = ShapeEncoder(latent_dim=latent_dim).to(device)
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    prototypes = torch.as_tensor(checkpoint["prototypes"], dtype=torch.float32, device=device)
    prototypes = F.normalize(prototypes, dim=1)
    image_size = int(checkpoint.get("image_size", 128))
    return encoder, prototypes, image_size


def list_mask_paths(mask_dir):
    paths = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    if not paths:
        raise FileNotFoundError("No projection masks found under %s" % mask_dir)
    return paths


def load_mask(path, image_size):
    img = Image.open(path).convert("L").resize((image_size, image_size), Image.NEAREST)
    arr = (np.asarray(img).astype(np.float32) > 127).astype(np.float32)
    return torch.from_numpy(arr[None])


def crop_cam_to_shape(cam, image_size=128, threshold=0.2):
    crops = []
    for item in cam:
        item = item.clamp(min=0)
        max_value = torch.max(item.detach())
        if max_value > 1e-6:
            norm = item / (torch.max(item) + 1e-6)
            mask = (item.detach() >= max_value * threshold)
            ys, xs = torch.where(mask)
            if ys.numel() > 0:
                y0, y1 = int(ys.min().item()), int(ys.max().item())
                x0, x1 = int(xs.min().item()), int(xs.max().item())
                pad_y = max((y1 - y0 + 1) // 8, 1)
                pad_x = max((x1 - x0 + 1) // 8, 1)
                y0 = max(y0 - pad_y, 0)
                y1 = min(y1 + pad_y, item.shape[0] - 1)
                x0 = max(x0 - pad_x, 0)
                x1 = min(x1 + pad_x, item.shape[1] - 1)
                crop = norm[y0:y1 + 1, x0:x1 + 1][None, None]
            else:
                crop = norm[None, None]
        else:
            crop = item[None, None]
        crop = F.interpolate(crop, size=(image_size, image_size), mode="bilinear", align_corners=False)
        crops.append(crop[0])
    return torch.stack(crops, dim=0)


def prototype_loss(features, prototypes):
    distances = torch.cdist(F.normalize(features, dim=1), F.normalize(prototypes, dim=1), p=2) ** 2
    return torch.min(distances, dim=1)[0].mean()

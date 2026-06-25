import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset

from shape_prior import ShapeAutoEncoder, list_mask_paths, load_mask


class ShapeMaskDataset(Dataset):
    def __init__(self, mask_dir, image_size):
        self.paths = list_mask_paths(mask_dir)
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return load_mask(self.paths[index], self.image_size)


@torch.no_grad()
def extract_features(model, data_loader, device):
    model.eval()
    feats = []
    for masks in data_loader:
        masks = masks.to(device)
        _, z = model(masks)
        feats.append(z.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask_dir", default=os.path.join("result", "plane_projections_solid", "masks"))
    parser.add_argument("--out", default=os.path.join("sess", "plane_shape_prior.pth"))
    parser.add_argument("--image_size", default=128, type=int)
    parser.add_argument("--latent_dim", default=32, type=int)
    parser.add_argument("--num_prototypes", default=12, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = ShapeMaskDataset(args.mask_dir, args.image_size)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    eval_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ShapeAutoEncoder(latent_dim=args.latent_dim, image_size=args.image_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for masks in data_loader:
            masks = masks.to(device)
            logits, _ = model(masks)
            loss = F.binary_cross_entropy_with_logits(logits, masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print("epoch:%03d/%03d loss:%.6f" % (epoch + 1, args.epochs, float(np.mean(losses))), flush=True)

    features = extract_features(model, eval_loader, device)
    n_clusters = min(args.num_prototypes, len(features))
    kmeans = KMeans(n_clusters=n_clusters, random_state=args.seed, n_init=10)
    kmeans.fit(features)
    prototypes = kmeans.cluster_centers_.astype(np.float32)

    torch.save({
        "encoder": model.encoder.state_dict(),
        "prototypes": prototypes,
        "latent_dim": args.latent_dim,
        "image_size": args.image_size,
        "num_prototypes": n_clusters,
        "mask_dir": args.mask_dir,
    }, args.out)
    print("saved shape prior: %s masks:%d prototypes:%d" % (os.path.abspath(args.out), len(dataset), n_clusters))


if __name__ == "__main__":
    main()

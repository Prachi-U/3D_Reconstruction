import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import open3d as o3d
from plyfile import PlyData
from typing import List, Dict, Tuple, Optional

def read_ply_fallback(path: str) -> Optional[np.ndarray]:
    """Try open3d first, fallback to plyfile.PlyData, return Nx3 float32 or None if unreadable."""
    try:
        pcd = o3d.io.read_point_cloud(path)
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pts.size == 0:
            # empty point cloud (0 points) -> return empty array
            return np.empty((0, 3), dtype=np.float32)
        return pts
    except Exception:
        # fallback using plyfile
        try:
            ply = PlyData.read(path)
            vert = None
            for el in ply.elements:
                if el.name == 'vertex':
                    vert = el.data
                    break
            if vert is None:
                return np.empty((0, 3), dtype=np.float32)
            names = vert.dtype.names
            if names is None:
                return np.empty((0, 3), dtype=np.float32)
            if all(n in names for n in ('x','y','z')):
                x = vert['x'].astype(np.float32)
                y = vert['y'].astype(np.float32)
                z = vert['z'].astype(np.float32)
                return np.stack([x,y,z], axis=-1)
            else:
                # fallback: take first three numeric fields
                vals = [vert[n].astype(np.float32) for n in names[:3]]
                return np.stack(vals, axis=-1)
        except Exception:
            return None

class ImageSilhouettePlyDataset(Dataset):
    def __init__(self, root_dir: str, split: str = 'train', image_size: Tuple[int,int]=(224,224), transform=None, require_ply: bool = False):
        self.root_dir = root_dir
        self.image_dir = os.path.join(root_dir, split, "images")
        self.silhouette_dir = os.path.join(root_dir, split, "silhouettes")
        self.ply_dir = os.path.join(root_dir, split, "plys")
        self.image_size = image_size
        self.transform = transform

        # build list of base names that have at least image + silhouette (ply optional)
        imgs = sorted([f for f in os.listdir(self.image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        self.samples = []
        for img in imgs:
            base = os.path.splitext(img)[0]
            sil_path = os.path.join(self.silhouette_dir, f"{base}.png")
            ply_path = os.path.join(self.ply_dir, f"{base}.ply")
            img_path = os.path.join(self.image_dir, img)
            if not os.path.isfile(sil_path):
                # skip if silhouette missing
                continue
            if require_ply and not os.path.isfile(ply_path):
                continue
            self.samples.append((img_path, sil_path, ply_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {root_dir}/{split} (images+silhouettes).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        img_path, sil_path, ply_path = self.samples[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        # image
        img = Image.open(img_path).convert("RGB").resize(self.image_size, Image.BILINEAR)
        image = np.array(img, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2,0,1)  # [3,H,W]

        # silhouette
        sil = Image.open(sil_path).convert("L").resize(self.image_size, Image.NEAREST)
        sil_arr = np.array(sil, dtype=np.float32) / 255.0
        silhouette = torch.from_numpy((sil_arr > 0.5).astype(np.float32)).unsqueeze(0)  # [1,H,W]

        # ply -> Nx3 float32, None if unreadable, empty array if zero points
        points_np = None
        if os.path.isfile(ply_path):
            points_np = read_ply_fallback(ply_path)

        if points_np is None:
            # unreadable -> return empty array and flag
            points_np = np.empty((0,3), dtype=np.float32)
            ply_status = "unreadable"
        elif points_np.shape[0] == 0:
            ply_status = "empty"
        else:
            ply_status = "ok"

        points = torch.from_numpy(points_np)  # shape [N,3] where N may be 0

        sample = {
            "image": image.float(),
            "silhouette": silhouette.float(),
            "points": points,        # variable-length tensor [N,3]
            "num_points": points.shape[0],
            "name": base_name,
            "ply_status": ply_status
        }

        if self.transform:
            sample["image"] = self.transform(sample["image"])

        return sample

def pad_collate_fn(batch: List[Dict], pad_value: float = 0.0) -> Dict:
    """
    Batch a list of samples (from __getitem__) into tensors.
    - images -> [B,3,H,W]
    - silhouettes -> [B,1,H,W]
    - points -> padded tensor [B, M, 3]
    - num_points -> [B] (original lengths)
    - names -> list[str]
    - ply_status -> list[str]
    """
    images = torch.stack([b["image"] for b in batch], dim=0)
    sils = torch.stack([b["silhouette"] for b in batch], dim=0)
    names = [b["name"] for b in batch]
    statuses = [b["ply_status"] for b in batch]
    lengths = torch.tensor([int(b["num_points"]) for b in batch], dtype=torch.long)

    # find max points
    max_n = int(lengths.max().item()) if len(lengths)>0 else 0
    if max_n == 0:
        # no points in any sample -> return (B,0,3) tensor or (B,1,3) if you prefer placeholders
        points_padded = torch.zeros((len(batch), 0, 3), dtype=torch.float32)
    else:
        points_padded = torch.full((len(batch), max_n, 3), pad_value, dtype=torch.float32)
        for i, b in enumerate(batch):
            pts = b["points"]
            if pts.numel() == 0:
                continue
            n = pts.shape[0]
            points_padded[i, :n, :] = pts

    return {
        "image": images,
        "silhouette": sils,
        "points": points_padded,
        "num_points": lengths,
        "name": names,
        "ply_status": statuses
    }

def get_dataloaders(root_dir: str, batch_size: int = 4, image_size=(224,224), num_workers: int = 2, transform=None, require_ply: bool=False):
    train_ds = ImageSilhouettePlyDataset(root_dir, split='train', image_size=image_size, transform=transform, require_ply=require_ply)
    test_ds = ImageSilhouettePlyDataset(root_dir, split='test', image_size=image_size, transform=transform, require_ply=require_ply)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=pad_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=pad_collate_fn)
    return train_loader, test_loader

# small debug helper
def print_batch_stats(batch):
    print("Image:", batch["image"].shape)
    print("Silhouette:", batch["silhouette"].shape)
    print("Points (padded):", batch["points"].shape)
    print("Num points (per sample):", batch["num_points"])
    print("Names:", batch["name"])
    print("PLY statuses:", batch["ply_status"])
    # print first non-empty cloud's first 5 points
    for i, npts in enumerate(batch["num_points"].tolist()):
        if npts > 0:
            print(f"First points for {batch['name'][i]} (show up to 5):")
            print(batch["points"][i, :min(5, npts), :])
            break

if __name__ == "__main__":
    root_dir = "dataset"
    train_loader, test_loader = get_dataloaders(root_dir, batch_size=4, num_workers=0)
    for batch in train_loader:
        print_batch_stats(batch)
        break


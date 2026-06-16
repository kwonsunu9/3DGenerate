import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as T

class ImagePointPairDataset(Dataset):
    def __init__(self, img_dir, npy_dir, use_augment=False, use_imagenet_norm=False):
        self.img_dir = Path(img_dir)
        self.npy_dir = Path(npy_dir)

        self.img_files = sorted(self.img_dir.glob("*.png"))
        transform_list = [T.Resize((224, 224))]
        if use_augment:
            transform_list.extend([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=12),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
            ])
        transform_list.append(T.ToTensor())
        if use_imagenet_norm:
            transform_list.append(
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )
        self.transform = T.Compose(transform_list)

        self.pairs = []
        for img in self.img_files:
            npy = self.npy_dir / (img.stem + ".npy")
            if npy.exists():
                self.pairs.append((img, npy))

        print(f"[PairDataset] {len(self.pairs)} pairs loaded.")

    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        img_path, npy_path = self.pairs[idx]

        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        pc = np.load(npy_path).astype(np.float32)
        pc = torch.from_numpy(pc)

        return img, pc
    
def build_pair_loader(
    img_dir,
    npy_dir,
    batch_size=4,
    num_workers=2,
    use_augment=False,
    use_imagenet_norm=False,
):
    dataset = ImagePointPairDataset(
        img_dir=img_dir,
        npy_dir=npy_dir,
        use_augment=use_augment,
        use_imagenet_norm=use_imagenet_norm,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True
    )
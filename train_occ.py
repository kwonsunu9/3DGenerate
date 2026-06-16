# train_occ.py
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from occ_dataloader import build_occ_loader
from model_vit_occ import ViTOccNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    loader = build_occ_loader(
        img_dir=r"D:\data\render_images",
        npy_dir=r"D:\data\npy_dataset\train",
        batch_size=1,     # ⭐ implicit에서는 반드시 1
        num_workers=0,    # ⭐ Windows 안정성 필수
    )

    model = ViTOccNet(pretrained=True).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=2e-4,
        weight_decay=1e-4,
    )

    for epoch in range(20):
        model.train()
        total_loss = 0.0

        pbar = tqdm(
            loader,
            desc=f"Epoch {epoch+1}",
            ncols=100,
            leave=False,
        )

        for img, q, occ in pbar:
            img = img.to(DEVICE, non_blocking=True)
            q = q.to(DEVICE, non_blocking=True)
            occ = occ.to(DEVICE, non_blocking=True)

            logits = model(img, q)
            loss = criterion(logits, occ)

            optimizer.zero_grad(set_to_none=True) 
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        avg_loss = total_loss / len(loader)
        print(f"[Epoch {epoch+1}] Avg Loss = {avg_loss:.6f}")

    torch.save(model.state_dict(), "vit_occ.pt")
    print("Saved: vit_occ.pt")


if __name__ == "__main__":
    main()
import torch
import torch.optim as optim
from pair_dataloader import build_pair_loader
from model_image2pc import ImageToPointCloud
from model_autoencoder import PointAutoencoder 
from train_autoencoder import chamfer_distance

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    loader = build_pair_loader(
        img_dir=r"render_images",
        npy_dir=r"npy_dataset/train",
        batch_size=4,
        num_workers=2
    )

    model = ImageToPointCloud().to(DEVICE)
    ae = PointAutoencoder(latent_dim=256, num_points=10000).to(DEVICE)
    ae.load_state_dict(torch.load("autoencoder.pt", map_location=DEVICE))
    model.decoder.load_state_dict(ae.decoder.state_dict())

    for p in model.decoder.parameters():
        p.requires_grad = False

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr = 1e-4
    )

    for epoch in range(10):
        model.train()
        total_loss = 0.0

        for img, gt_pc in loader:
            img = img.to(DEVICE)
            gt_pc = gt_pc.to(DEVICE)

            pred_pc = model(img)
            loss = chamfer_distance(pred_pc, gt_pc)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {(epoch + 1)}: Loss = {total_loss / len(loader):.6f}")

    torch.save(model.state_dict(), "image2pc.pt")
    print("Model Saved : image2pc.pt")

if __name__ == "__main__":
    main()
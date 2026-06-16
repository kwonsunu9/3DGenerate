# test_occ_loader.py
from occ_dataloader import build_occ_loader

def main():
    loader = build_occ_loader(
        img_dir=r"D:\data\render_images",
        npy_dir=r"D:\data\npy_dataset\train",
        batch_size=4,
        num_workers=2,
    )

    img, q, occ = next(iter(loader))

    print("img :", img.shape)
    print("q   :", q.shape)
    print("occ :", occ.shape)
    print("occ ratio :", occ.mean().item())

if __name__ == "__main__":
    main()

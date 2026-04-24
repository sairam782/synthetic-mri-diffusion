import os

import cv2
import nibabel as nib
import numpy as np
import torch
from monai.networks.schedulers import DDPMScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import diffusion_model


DATASET_DIR = "data/brats"
SLICE_DIR = "data/slices"
CHECKPOINT_DIR = "checkpoints"

IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 20
TIMESTEPS = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Running on:", DEVICE)

os.makedirs(SLICE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def extract_slices():

    print("Extracting MRI slices")

    slice_count = 0

    for root, _, files in os.walk(DATASET_DIR):

        for file in files:

            if not (file.endswith(".nii") or file.endswith(".nii.gz")):
                continue

            path = os.path.join(root, file)

            volume = nib.load(path).get_fdata()

            for i in range(volume.shape[2]):

                img = volume[:, :, i]

                if np.max(img) == 0:
                    continue

                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

                img_range = img.max() - img.min()
                if img_range == 0:
                    continue

                img = (img - img.min()) / img_range

                img = (img * 255).astype("uint8")

                cv2.imwrite(f"{SLICE_DIR}/slice_{slice_count}.png", img)

                slice_count += 1

    print("Total slices:", slice_count)


class MRIDataset(Dataset):

    def __init__(self, image_dir):

        self.images = sorted(
            file_name for file_name in os.listdir(image_dir)
            if file_name.lower().endswith(".png")
        )
        self.image_dir = image_dir

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        path = os.path.join(self.image_dir, self.images[idx])

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        img = img.astype(np.float32) / 255.0

        img = np.expand_dims(img, 0)

        return torch.tensor(img)


def train():

    dataset = MRIDataset(SLICE_DIR)
    if len(dataset) == 0:
        raise ValueError(
            f"No PNG slices found in {SLICE_DIR}. "
            "Run slice extraction on a populated dataset first."
        )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = diffusion_model().to(DEVICE)

    scheduler = DDPMScheduler(
        num_train_timesteps=TIMESTEPS,
        beta_start=0.0001,
        beta_end=0.02
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    print("Starting training")

    for epoch in range(EPOCHS):

        pbar = tqdm(loader)

        for images in pbar:

            images = images.to(DEVICE)

            noise = torch.randn_like(images)

            timesteps = torch.randint(
                0, TIMESTEPS, (images.shape[0],), device=DEVICE
            )

            noisy_images = scheduler.add_noise(images, noise, timesteps)

            noise_pred = model(noisy_images, timesteps)

            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_description(f"Epoch {epoch} Loss {loss.item():.5f}")

        torch.save(
            model.state_dict(),
            f"{CHECKPOINT_DIR}/diffusion_epoch_{epoch}.pth"
        )

    print("Training finished")


if __name__ == "__main__":

    extract_slices()

    train()

import os

import cv2
import numpy as np
import torch
from tqdm import tqdm
from monai.networks.schedulers import DDPMScheduler

from model import diffusion_model


CHECKPOINT_DIR = "checkpoints"

OUTPUT_DIR = "synthetic_images"

IMAGE_SIZE = 128
NUM_IMAGES = 50
TIMESTEPS = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_latest_checkpoint():
    checkpoints = sorted(
        file_name for file_name in os.listdir(CHECKPOINT_DIR)
        if file_name.startswith("diffusion_epoch_") and file_name.endswith(".pth")
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No diffusion checkpoints found in {CHECKPOINT_DIR}."
        )
    return os.path.join(CHECKPOINT_DIR, checkpoints[-1])


def main():
    print("Generating synthetic MRI images")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    checkpoint_path = get_latest_checkpoint()

    model = diffusion_model().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()

    scheduler = DDPMScheduler(
        num_train_timesteps=TIMESTEPS,
        beta_start=0.0001,
        beta_end=0.02
    )

    for i in tqdm(range(NUM_IMAGES)):
        sample = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)

        for t in reversed(range(TIMESTEPS)):
            timestep = torch.tensor([t], device=DEVICE)

            with torch.no_grad():
                noise_pred = model(sample, timestep)

            step_output = scheduler.step(noise_pred, t, sample)
            sample = (
                step_output[0]
                if isinstance(step_output, tuple)
                else step_output.prev_sample
            )

        img = sample.squeeze().cpu().numpy()
        img_range = img.max() - img.min()
        if img_range == 0:
            img = np.zeros_like(img, dtype=np.uint8)
        else:
            img = ((img - img.min()) / img_range * 255).astype(np.uint8)

        cv2.imwrite(f"{OUTPUT_DIR}/synthetic_{i}.png", img)

    print("Synthetic images generated")


if __name__ == "__main__":
    main()

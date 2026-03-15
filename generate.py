import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from monai.networks.schedulers import DDPMScheduler

from models import diffusion_model


CHECKPOINT = "checkpoints/diffusion_epoch_20.pth"

OUTPUT_DIR = "synthetic_images"

IMAGE_SIZE = 128
NUM_IMAGES = 50
TIMESTEPS = 1000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Generating synthetic MRI images")

os.makedirs(OUTPUT_DIR, exist_ok=True)


model = diffusion_model()

model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))

model = model.to(DEVICE)

model.eval()


scheduler = DDPMScheduler(
    num_train_timesteps=TIMESTEPS,
    beta_start=0.0001,
    beta_end=0.02
)


for i in tqdm(range(NUM_IMAGES)):

    sample = torch.randn(1,1,IMAGE_SIZE,IMAGE_SIZE).to(DEVICE)

    for t in reversed(range(TIMESTEPS)):

        timestep = torch.tensor([t], device=DEVICE)

        with torch.no_grad():
            noise_pred = model(sample, timestep)

        sample, _ = scheduler.step(noise_pred, t, sample)

    img = sample.squeeze().cpu().numpy()

    img = (img - img.min())/(img.max()-img.min())

    img = (img*255).astype(np.uint8)

    cv2.imwrite(f"{OUTPUT_DIR}/synthetic_{i}.png", img)

print("Synthetic images generated")
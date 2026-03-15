# Synthetic MRI Generation for Brain Tumor Classification

This project generates synthetic MRI brain slices using a **2D Denoising Diffusion Model built with MONAI**.  
The goal is to address **rare tumor data scarcity** in pediatric brain tumor datasets by augmenting the dataset with realistic synthetic MRI images.

## Project Pipeline

BraTS-PED MRI volumes (.nii)  
- Slice extraction and preprocessing  
- Diffusion model training (MONAI UNet)  
- Synthetic MRI generation  
- Integration into tumor classification pipeline

## Dataset

BraTS-PED 2024 dataset

MRI volumes were converted into **2D axial slices** for training the diffusion model.

## Training Environment

The experiments were run on **Kaggle notebooks**.

- GPU: **Tesla T4**
- Parallel GPU usage: **2 GPUs using PyTorch DataParallel**
- Training performed in multiple sessions due to notebook limits
- Total training time: **~30 hours**

The dataset contained **over 150k MRI slices**, which required training in stages.

## Model

The diffusion model uses:

- MONAI `DiffusionModelUNet`
- 2D architecture
- Linear beta noise scheduler
- Reverse diffusion sampling

## Generated Outputs

Below are examples of synthetic MRI slices produced by the trained model.

### Output 1
![Synthetic MRI Example](/Users/abhishek/Desktop/Projects/syntheticMRIgen/output/syn_82.png)

### Output 2
![Synthetic MRI Example](/Users/abhishek/Desktop/Projects/syntheticMRIgen/output/syn_99.png)

### Output 2
![Synthetic MRI Example](/Users/abhishek/Desktop/Projects/syntheticMRIgen/output/syn_182.png)

## Future Work

- Improve image fidelity with longer diffusion training
- Use conditional diffusion models
- Extend to 3D MRI generation
- Integrate with advanced tumor segmentation models

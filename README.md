# Convolutional Variational Autoencoder for Cat Faces

A PyTorch convolutional VAE for RGB image reconstruction and unconditional generation from a 128-dimensional Gaussian latent space.

## Dataset and preprocessing

29,843 cat images, cropped using facial landmarks when available, resized to 256 × 256 and normalized to [0, 1]. The fixed 90/10 split contains 26,859 training and 2,984 validation images.

## Architecture

`RGB image → Convolutional encoder → Mean and log-variance → Reparameterization → Transposed-convolution decoder`

The encoder uses three stride-2 convolutions (32, 64, 128 channels). The decoder reconstructs images with sigmoid output. The objective combines summed pixel binary cross-entropy and analytic KL divergence.

## Training configuration

| Parameter | Value |
|---|---|
| Latent dimension | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8 |
| Epochs | 50 |
| KL weight (beta) | 1 |

## Experimental results

| Loss per image | Epoch 1 | Epoch 50 |
|---|---:|---:|
| Training total | 113391.108 | 106941.858 |
| Validation total | 110509.199 | 108357.913 |

Deterministic posterior-mean reconstruction across complete splits:

| Split | MSE | BCE | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Train | 0.001556 | 0.542180 | 28.525 | 0.819531 |
| Validation | 0.003162 | 0.549150 | 26.536 | 0.751416 |

Reconstructions retain facial structure in many cases, whereas prior-generated samples are substantially blurred and often lack coherent anatomy.

## Getting started

Install CUDA-enabled PyTorch, torchvision, NumPy, OpenCV, Pillow, Matplotlib, pandas, SciPy, scikit-image, tqdm and Jupyter. Open [vae.ipynb](vae.ipynb). Supply the trusted cat ZIP at `checkpoints/vae_q4/dataset/cat_dataset.zip` or configure the notebook's dataset path. Data and trained weights are not included.

## Limitations and attribution

Reconstruction quality does not establish generative fidelity. No FID, controlled beta sweep or repeated-seed analysis was conducted. Results are from the original experiment. Adapted from academic starter material; verify publication rights for code and data.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the input directory (standard: `data/`). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests check notebook syntax and selected model behavior; the full training runs are not part of the test suite.

# Variational Autoencoder for Cat Images

Convolutional VAE for 256×256 RGB images with a 128-dimensional probabilistic latent representation, BCE reconstruction loss and KL regularization.

## Recorded results
| Validation metric | Value |
|---|---:|
| PSNR | 26.54 dB |
| SSIM | 0.7514 |
| MSE | 0.003162 |

Trained for 50 epochs on a dataset of 29,843 images. Reconstruction quality exceeded the observed quality of prior-generated samples.

## Run
Install PyTorch, torchvision and notebook dependencies. Supply the original trusted cat-image archive using the dataset configuration in `vae.ipynb`. CUDA is required by the current training configuration. Data and checkpoints are not included.

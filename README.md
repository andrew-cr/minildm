# miniLDM

[Blog Post](https://andrew-cr.github.io/posts/minildm/)

miniLDM is a codebase for training small autoencoders and latent diffusion models (LDM) on the CIFAR10 dataset.

We make use of torch compile and mixed precision for efficiency. The VAE can be trained in ~1 hour and the diffusion model in ~17 hours on a single RTX 3060 GPU getting a final FID of ~15.

We include quality of life wandb logging code which tracks train, val and FID during training.

We use a small version of the [FLUX.1 autoencoder](https://github.com/black-forest-labs/flux) for the VAE and a small [DiT network](https://github.com/facebookresearch/DiT) for the diffusion model. The generative diffusion model is formulated as a v-prediction flow matching model for simplicity.

# Installation

We use the uv package manager which can be installed [here](https://docs.astral.sh/uv/getting-started/installation/).

Then run the following in the project root:
```bash
uv sync
uv pip install -e .
```

# End-to-End Commands

First create CIFAR10 statistics using the pytorch-fid library for future FID calculations
```bash
uv run scripts/cache_fid_stats.py
```

Training the autoencoder
```bash
uv run train.py --config-name autoencoder
```
This will save the run in an `outputs/YYYY-MM-DD/HH-MM-SS` directory

Then we need to convert the CIFAR10 dataset to latents and save them using the trained VAE. We can use the checkpoint that achieved the best validation loss.

```bash
uv run scripts/encode_dataset.py /path/to/outputs/YYYY-MM-DD/HH-MM-SS --checkpoint_prefix best_val
```

Now also point the flow-matching config to the trained VAE run by updating `logging.vae_path` to the `./outputs/YYYY-MM-DD/HH-MM-SS` directory of the VAE. This is required for decoding intermediate samples during training for logging FID.

Now train the flow matching model
```bash
uv run train.py --config-name flow_matching
```

# Efficiency

By default all models are trained with torch compile and in fp16 precision. For GPUs that support bf16, this can be changed in the config `training.precision` to `bf16`.

Profiling is disabled by default but can be turned on with `training.use_profiler: true`. This will save a json file in a `profiler_logs` directory with the profiler results. Remember to also reduce the number of total training steps when running a profiling run.

# Samples

![example images](assets/samples.png)

# License

This repository contains code under multiple licenses:

- Apache-2.0: minildm/network.py (Encoder and Decoder)
- CC BY-NC 4.0 (non-commercial only): minildm/network.py (Diffusion Transformer)

# Citing
If you found this repository helpful to build off of, you could consider using the following Bibtex.
```
@misc{minildm,
  author = {Andrew Campbell},
  title = {miniLDM: A codebase for training small autoencoders and latent diffusion models on the CIFAR10 dataset},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  url = {https://github.com/andrew-cr/minildm},
}
```


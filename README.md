# AImages
![](img/forest%20sky.png)

A script for generating images that contain hidden text using SDXL and ControlNet.

Blog post and motivation: https://www.factsmachine.ai/p/hidden-in-plain-sight

## Features
- **SDXL Support**: Uses Stable Diffusion XL for higher quality images.
- **Local Execution**: Run on your own NVIDIA GPU.
- **Modal Support**: Run on Modal GPUs for easy scaling.
- **Hidden Text/QR Code Monster**: Uses the latest SDXL ControlNet for embedding text or QR codes.

## Setup

### Local Installation
To run the script locally, ensure you have an NVIDIA GPU and CUDA installed.

```bash
git clone https://github.com/jlowin/aimages
cd aimages
pip install -e .
```

### Modal Setup
If you want to run on [Modal](https://www.modal.com), set up your Modal account and install the dependencies:

```bash
pip install modal
modal setup
```

## Running

### Local Run
You can run the script using the `aimages` command (installed via pip) or directly with python:

```bash
aimages --control-image-path img/example.png --prompt "a beautiful landscape"
```

### Modal Run
To run on Modal, use the `--run-modal` flag:

```bash
aimages --control-image-path img/example.png --prompt "a beautiful landscape" --run-modal
```
Alternatively, you can use the `modal run` command:
```bash
modal run aimages/sd_controlnet.py --control-image-path img/example.png --prompt "a beautiful landscape"
```

## Options

| Setting | Default | Notes |
| --- | ---: | --- | 
| `--control-image-path` | (required) | Path to the black and white image with text. |
| `--prompt` | (required) | The prompt for image generation. |
| `--negative-prompt` | | Description of what to avoid. |
| `--output-path` | `outputs` | Directory to save generated images. |
| `--seed` | | Fixed seed for reproducibility. |
| `--steps` | 30 | Number of iterations. |
| `--n` | 1 | Number of images to generate. |
| `--guidance-scale` | 7.5 | Strength of the prompt. |
| `--controlnet-conditioning-scale` | 1.35 | Strength of the hidden text effect. |
| `--width` / `--height` | 1024 | Image dimensions (SDXL works best at 1024x1024). |
| `--sd-model` | `stabilityai/stable-diffusion-xl-base-1.0` | The base Stable Diffusion model. |
| `--controlnet-model` | `monster-labs/control_v1p_sdxl_qrcode_monster` | The ControlNet model. |
| `--run-modal` | `False` | Whether to run on Modal GPUs. |

## Development

The project is structured as a standard Python package.
- `aimages/`: Contains the main source code.
- `pyproject.toml`: Package configuration and dependencies.
- `requirements.txt`: List of dependencies.

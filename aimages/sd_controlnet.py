import argparse
import base64
import io
import os
import random
import sys
from pathlib import Path
from typing import Union, Optional, List

# Modal-specific setup
try:
    import modal
    from modal import App, Image, method, enter
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False
    # Define dummy decorators for when modal is not available
    class Dummy:
        def __call__(self, *args, **kwargs):
            return lambda x: x
        def __getattr__(self, name):
            return Dummy()
    modal = Dummy()
    App = Dummy()
    Image = Dummy()
    method = Dummy
    enter = Dummy

# Constants
TRANSFORMERS_CACHE = "/cache"
DEFAULT_SDXL_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_CONTROLNET_MODEL = "monster-labs/control_v1p_sdxl_qrcode_monster"

if MODAL_AVAILABLE:
    app = modal.App("aimages")
else:
    class DummyApp:
        def cls(self, *args, **kwargs): return lambda x: x
        def local_entrypoint(self, *args, **kwargs): return lambda x: x
    app = DummyApp()

def download_models():
    """Function used by Modal to pre-download models into the image."""
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    # Download SDXL ControlNet
    print(f"Downloading ControlNet: {DEFAULT_CONTROLNET_MODEL}")
    ControlNetModel.from_pretrained(
        DEFAULT_CONTROLNET_MODEL,
        torch_dtype=torch.float16,
        use_safetensors=True,
        cache_dir=TRANSFORMERS_CACHE,
    )

    # Download SDXL Base
    print(f"Downloading SDXL: {DEFAULT_SDXL_MODEL}")
    StableDiffusionXLControlNetPipeline.from_pretrained(
        DEFAULT_SDXL_MODEL,
        torch_dtype=torch.float16,
        use_safetensors=True,
        cache_dir=TRANSFORMERS_CACHE,
    )

def get_image():
    """Defines the Modal image."""
    if not MODAL_AVAILABLE:
        return None

    return (
        modal.Image.debian_slim(python_version="3.10")
        .pip_install(
            "diffusers>=0.26.0",
            "transformers>=4.38.0",
            "accelerate>=0.27.0",
            "torch>=2.2.0",
            "torchvision",
            "safetensors",
            "opencv-python-headless",
            "Pillow",
            "ftfy",
        )
        .run_function(download_models)
    )

image = get_image()

class InferenceEngine:
    def __init__(self):
        import torch
        self.pipe = None
        self.current_sd_model = None
        self.current_controlnet_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("WARNING: CUDA not available, running on CPU")

    def load_pipeline(self, sd_model: str, controlnet_model: str, scheduler_name: str):
        import torch
        from diffusers import (
            ControlNetModel,
            StableDiffusionXLControlNetPipeline,
            StableDiffusionControlNetPipeline,
        )

        if (self.pipe is not None and
            self.current_sd_model == sd_model and
            self.current_controlnet_model == controlnet_model):
            return self.pipe

        print(f"Loading pipeline: SD={sd_model}, ControlNet={controlnet_model}...")

        # Determine if it's SDXL or SD1.5
        is_xl = "xl" in sd_model.lower() or "xl" in controlnet_model.lower()

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Use local cache if it exists (Modal)
        cache_dir = TRANSFORMERS_CACHE if os.path.exists(TRANSFORMERS_CACHE) else None

        controlnet = ControlNetModel.from_pretrained(
            controlnet_model,
            torch_dtype=dtype,
            use_safetensors=True,
            cache_dir=cache_dir,
            token=os.getenv("HUGGINGFACE_TOKEN"),
        )

        if is_xl:
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                sd_model,
                controlnet=controlnet,
                torch_dtype=dtype,
                use_safetensors=True,
                cache_dir=cache_dir,
                token=os.getenv("HUGGINGFACE_TOKEN"),
            )
        else:
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                sd_model,
                controlnet=controlnet,
                torch_dtype=dtype,
                use_safetensors=True,
                cache_dir=cache_dir,
                token=os.getenv("HUGGINGFACE_TOKEN"),
            )

        pipe.scheduler = self.get_scheduler(pipe.scheduler.config, scheduler_name)

        if self.device == "cuda":
            pipe.to(self.device)
            if not is_xl:
                pipe.enable_xformers_memory_efficient_attention()
            pipe.enable_attention_slicing()

        self.pipe = pipe
        self.current_sd_model = sd_model
        self.current_controlnet_model = controlnet_model
        return pipe

    def get_scheduler(self, config, scheduler_name: str):
        from diffusers import (
            DDIMScheduler,
            DPMSolverMultistepScheduler,
            HeunDiscreteScheduler,
            EulerAncestralDiscreteScheduler,
            EulerDiscreteScheduler,
            UniPCMultistepScheduler,
            DEISMultistepScheduler,
        )

        schedulers = {
            "DPM++ 2M Karras": DPMSolverMultistepScheduler.from_config(config, use_karras=True),
            "DPM++ Karras SDE": DPMSolverMultistepScheduler.from_config(
                config, use_karras=True, algorithm_type="sde-dpmsolver++"
            ),
            "Heun": HeunDiscreteScheduler.from_config(config),
            "Euler a": EulerAncestralDiscreteScheduler.from_config(config),
            "Euler": EulerDiscreteScheduler.from_config(config),
            "DDIM": DDIMScheduler.from_config(config),
            "DEIS": DEISMultistepScheduler.from_config(config),
            "UniPC": UniPCMultistepScheduler.from_config(config),
        }
        # Support both name formats
        if scheduler_name == "UniPCMultistep":
            scheduler_name = "UniPC"

        return schedulers.get(scheduler_name, schedulers["UniPC"])

    def run(
        self,
        prompt: str,
        negative_prompt: str,
        control_image, # PIL.Image.Image
        num_images: int,
        steps: int,
        seed: Optional[int],
        guidance_scale: float,
        controlnet_conditioning_scale: float,
        width: int,
        height: int,
        sd_model: str,
        controlnet_model: str,
        scheduler: str,
    ) -> List[bytes]:
        import torch
        pipe = self.load_pipeline(sd_model, controlnet_model, scheduler)

        if seed is None:
            seed = random.getrandbits(32)

        generators = [torch.Generator(device=self.device).manual_seed(seed + i) for i in range(num_images)]
        print(f"Using seed: {seed}")

        # SDXL handles resolution better at 1024x1024
        is_xl = "xl" in sd_model.lower()
        if is_xl and (width < 1024 or height < 1024):
            print("Warning: SDXL works best with at least 1024x1024 resolution.")

        output = pipe(
            prompt=[prompt] * num_images,
            negative_prompt=[negative_prompt] * num_images,
            image=control_image,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            generator=generators,
            width=width,
            height=height,
        )

        results = []
        for image in output.images:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            results.append(buf.getvalue())
        return results

@app.cls(gpu="a10g", image=image, timeout=600) if MODAL_AVAILABLE else lambda x: x
class ModalStableDiffusion:
    @enter() if MODAL_AVAILABLE else lambda x: x
    def setup(self):
        self.engine = InferenceEngine()

    @method() if MODAL_AVAILABLE else lambda x: x
    def run_inference(self, **kwargs) -> List[bytes]:
        import PIL.Image
        # Convert base64 control image back to PIL
        if "control_image_b64" in kwargs:
            control_image_bytes = base64.b64decode(kwargs.pop("control_image_b64"))
            kwargs["control_image"] = PIL.Image.open(io.BytesIO(control_image_bytes))

        # Map num_images if needed
        if "n" in kwargs:
            kwargs["num_images"] = kwargs.pop("n")

        return self.engine.run(**kwargs)

def run_local(args):
    import PIL.Image
    engine = InferenceEngine()

    control_image = PIL.Image.open(args.control_image_path).convert("RGB")

    prompt = ", ".join([args.prompt, "stunning quality", "highly detailed", "8k", "cinematic"])
    neg_prompt = ", ".join([args.negative_prompt or "", "ugly", "bad hands", "bad anatomy", "low quality", "cropped"])

    images = engine.run(
        prompt=prompt,
        negative_prompt=neg_prompt,
        control_image=control_image,
        num_images=args.n,
        steps=args.steps,
        seed=args.seed,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_conditioning_scale,
        width=args.width,
        height=args.height,
        sd_model=args.sd_model,
        controlnet_model=args.controlnet_model,
        scheduler=args.scheduler,
    )

    save_images(images, args.output_path)

def save_images(images: List[bytes], output_path: str):
    path = Path(output_path)
    path.mkdir(exist_ok=True, parents=True)

    output_index = len(list(path.glob("aimage_*.png")))
    for i, image_bytes in enumerate(images):
        file_path = path / f"aimage_{output_index + 1}_{i + 1}.png"
        with open(file_path, "wb") as f:
            f.write(image_bytes)
        print(f"Image written to {file_path}")

        # Try to open the image locally
        try:
            if sys.platform == "darwin":
                os.system(f"open {file_path}")
            elif sys.platform == "linux":
                os.system(f"xdg-open {file_path} > /dev/null 2>&1 &")
        except Exception:
            pass

@app.local_entrypoint() if MODAL_AVAILABLE else lambda x: x
def main(
    prompt: str,
    control_image_path: str,
    output_path: str = "outputs",
    negative_prompt: str = "",
    seed: int = None,
    steps: int = 30,
    n: int = 1,
    sd_model: str = DEFAULT_SDXL_MODEL,
    controlnet_model: str = DEFAULT_CONTROLNET_MODEL,
    guidance_scale: float = 7.5,
    controlnet_conditioning_scale: float = 1.35,
    scheduler: str = "UniPC",
    width: int = 1024,
    height: int = 1024,
    run_modal: bool = False,
):
    if run_modal:
        if not MODAL_AVAILABLE:
            print("Modal is not installed. Run 'pip install modal' to use --run-modal")
            return

        with open(control_image_path, "rb") as f:
            control_image_b64 = base64.b64encode(f.read()).decode()

        print("Running on Modal...")
        sd = ModalStableDiffusion()
        images = sd.run_inference.remote(
            prompt=prompt,
            negative_prompt=negative_prompt,
            control_image_b64=control_image_b64,
            n=n,
            steps=steps,
            seed=seed,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            width=width,
            height=height,
            sd_model=sd_model,
            controlnet_model=controlnet_model,
            scheduler=scheduler,
        )
        save_images(images, output_path)
    else:
        # Create a namespace-like object to mimic argparse if we were using it
        class Args:
            pass
        args = Args()
        args.prompt = prompt
        args.control_image_path = control_image_path
        args.output_path = output_path
        args.negative_prompt = negative_prompt
        args.seed = seed
        args.steps = steps
        args.n = n
        args.sd_model = sd_model
        args.controlnet_model = controlnet_model
        args.guidance_scale = guidance_scale
        args.controlnet_conditioning_scale = controlnet_conditioning_scale
        args.scheduler = scheduler
        args.width = width
        args.height = height

        run_local(args)

def cli():
    parser = argparse.ArgumentParser(description="Generate images with hidden text.")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--control-image-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, default="outputs")
    parser.add_argument("--negative-prompt", type=str, default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--sd-model", type=str, default=DEFAULT_SDXL_MODEL)
    parser.add_argument("--controlnet-model", type=str, default=DEFAULT_CONTROLNET_MODEL)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=1.35)
    parser.add_argument("--scheduler", type=str, default="UniPC")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--run-modal", action="store_true")

    args = parser.parse_args()

    main(
        prompt=args.prompt,
        control_image_path=args.control_image_path,
        output_path=args.output_path,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        steps=args.steps,
        n=args.n,
        sd_model=args.sd_model,
        controlnet_model=args.controlnet_model,
        guidance_scale=args.guidance_scale,
        controlnet_conditioning_scale=args.controlnet_conditioning_scale,
        scheduler=args.scheduler,
        width=args.width,
        height=args.height,
        run_modal=args.run_modal
    )

if __name__ == "__main__":
    cli()

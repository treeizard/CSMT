"""Offline image adapters for the four checkpoints in the driving study."""

import json
import os
import random
import time
from importlib import metadata
from pathlib import Path

from csmt.io import digest

# HF repositories, immutable revisions and total expected safetensors bytes.
MODELS = {
    "qwen-drive": (
        "Qwen/Qwen-Drive-1.0-4B",
        "28484089a7cc8c335cf5089fb0745cf7c49b6eaa",
        9078630512,
    ),
    "qwen35": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 9319828096),
    "gemma3": ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767", 8600277880),
    "phi4": (
        "microsoft/Phi-4-multimodal-instruct",
        "93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        11149227208,
    ),
}
# Microsoft's phi4mm release includes a custom processor and LoRA-aware model.
PHI_SOURCE = {
    "configuration_phi4mm.py": "bd9609bd47ba0c87788011e5158a8bd3e1e93165a82a9b764eb7cb048006c949",
    "modeling_phi4mm.py": "e2b44eb7a66d6cc54524cee1ff9ba92d0658d435ea8900329ea0dbdb85c6439d",
    "processing_phi4mm.py": "84914d3e12256b4e2186e040c9830c11408468b6774f42afe85e6f8de2626d50",
    "vision_siglip_navit.py": "7d5c053341ee9c099126fe675d5dcdc0ed5c0246f92fffdec78a1ab2f804e28d",
    "speech_conformer_encoder.py": "3742827e945732cc5deea4a95e14004da037044431a94e3f3fac26239e614e3a",
}
INFERENCE = {
    "seed": 42,
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 600,
    "batch_size": 1,
    "attention": "sdpa",
    "dtype": "bfloat16",
}


def snapshot(name):
    repo, revision, size = MODELS[name]
    hub = Path(os.environ["HF_HUB_CACHE"])
    path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    weights = list(path.glob("*.safetensors"))
    if sum(f.stat().st_size for f in weights) != size:
        raise ValueError(f"Incomplete checkpoint at {path}")
    for file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    ]:
        if not (path / file).is_file():
            raise FileNotFoundError(path / file)
    if name == "phi4":
        for file, expected in PHI_SOURCE.items():
            if digest(path / file) != expected:
                raise ValueError(f"Unexpected Phi code in {path / file}")
    return path


def processor(name, path):
    from transformers import AutoProcessor

    if name == "qwen-drive":
        from qwen_drive.configuration_qwen_drive import QwenDriveConfig
        from qwen_drive.scene import QwenDriveProcessor
        from transformers import AutoTokenizer

        return QwenDriveProcessor(
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            QwenDriveConfig.from_pretrained(path, local_files_only=True),
        )
    return AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=name == "phi4"
    )


def encode(name, proc, image, prompt):
    from PIL import Image

    if name == "qwen-drive":
        return proc.encode_vqa([str(image)], prompt, device="cpu")
    with Image.open(image) as source:
        rgb = source.convert("RGB")
    if name == "phi4":
        text = f"<|user|><|image_1|>{prompt}<|end|><|assistant|>"
    else:
        message = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        options = {"enable_thinking": False} if name == "qwen35" else {}
        text = proc.apply_chat_template(
            message, add_generation_prompt=True, tokenize=False, **options
        )
    return proc(text=text, images=rgb, return_tensors="pt")


def check_inputs(name, image, prompt):
    """Run the real image processor offline without allocating model weights."""
    path = snapshot(name)
    proc = processor(name, path)
    batch = encode(name, proc, image, prompt)
    ids = batch["input_ids"][0]
    shapes = {k: list(v.shape) for k, v in batch.items() if hasattr(v, "shape")}
    if not any(
        k in ("pixel_values", "input_image_embeds") and v and all(v) for k, v in shapes.items()
    ):
        raise RuntimeError(f"Missing image tensor for {name}: {shapes}")
    config = json.loads((path / "config.json").read_text())
    config = config.get("vlm_config", config)
    limit = config.get("text_config", config).get("max_position_embeddings")
    if limit and len(ids) + INFERENCE["max_new_tokens"] > limit:
        raise RuntimeError(f"Insufficient context for {name}")
    if "P8" not in proc.tokenizer.decode(ids, skip_special_tokens=True):
        raise RuntimeError("Last path absent from tokenized prompt")
    return {
        "model": name,
        "revision": path.name,
        "tensors": shapes,
        "context": limit,
        "transformers": metadata.version("transformers"),
        "torch": metadata.version("torch"),
    }


class Model:
    def __init__(self, name):
        self.name = name
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use a CUDA node supporting bfloat16")
        path = snapshot(self.name)
        if self.name == "qwen-drive":
            from csmt.driving_backend import DrivingGenerator

            self.model = DrivingGenerator(path, INFERENCE)
            return
        self.proc = processor(self.name, path)
        options = {
            "local_files_only": True,
            "attn_implementation": INFERENCE["attention"],
            "use_safetensors": True,
            "output_loading_info": True,
        }
        if self.name == "phi4":
            from transformers import AutoConfig
            from transformers import AutoModelForCausalLM as Loader

            # The released config explicitly selects FlashAttention 2. A loader
            # keyword alone leaves that setting in place on Transformers 4.48.
            config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=True)
            config._attn_implementation = INFERENCE["attention"]
            options.update(config=config, trust_remote_code=True, torch_dtype=torch.bfloat16)
        else:
            from transformers import AutoModelForImageTextToText as Loader

            options.update(dtype=torch.bfloat16)
        model, info = Loader.from_pretrained(path, **options)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"{key} in {self.name}: {str(info[key])[:500]}")
        self.model = model.to("cuda:0").eval()

    def generate(self, image, prompt):
        import numpy as np
        import torch

        if self.name == "qwen-drive":
            return self.model.generate(image, prompt)
        seed = INFERENCE["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        batch = encode(self.name, self.proc, image, prompt).to("cuda:0")
        n = batch["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(
                **batch, do_sample=False, num_beams=1, max_new_tokens=INFERENCE["max_new_tokens"]
            )
        ids = output[0, n:].tolist()
        raw = self.proc.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        torch.cuda.synchronize()
        return {
            "raw_model_output": raw,
            "input_tokens": n,
            "output_tokens": len(ids),
            "output_token_ids": ids,
            "generation_elapsed_s": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

"""Pinned driving-trained Qwen VLM, using its unchanged text/image architecture.

The released root checkpoint contains the shared VLM; planner/perception heads
are separate. Native Transformers loading avoids allocating an unused random
planning expert. Loading information is checked before any assessment call.
"""

import json
import time
from pathlib import Path


def vlm_configuration(config):
    if (
        config.get("model_type") != "qwen_drive"
        or config.get("vlm_config", {}).get("model_type") != "qwen3_5"
    ):
        raise ValueError("Expected the released Qwen-Drive shared Qwen3.5 VLM")
    return config["vlm_config"]


class DrivingGenerator:
    def __init__(self, snapshot, inference, device="cuda:0"):
        import torch
        from qwen_drive.configuration_qwen_drive import QwenDriveConfig
        from qwen_drive.scene import QwenDriveProcessor
        from transformers import (
            AutoTokenizer,
            Qwen3_5Config,
            Qwen3_5ForConditionalGeneration,
        )

        self.torch, self.device, self.inference = torch, device, inference
        self.snapshot = Path(snapshot)
        config = Qwen3_5Config.from_dict(
            vlm_configuration(json.loads((self.snapshot / "config.json").read_text()))
        )
        self.model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.snapshot,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation=inference["attention"],
            key_mapping={r"^vlm\.": ""},
            output_loading_info=True,
            local_files_only=True,
        )
        self.loading_info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        if any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise RuntimeError("Checkpoint/model parameter mismatch: " + str(info))
        self.model.to(device).eval()
        self.processor = QwenDriveProcessor(
            AutoTokenizer.from_pretrained(self.snapshot, local_files_only=True),
            QwenDriveConfig.from_pretrained(self.snapshot, local_files_only=True),
        )
        self.image_token_id = config.image_token_id

    def generate(self, image_path, prompt_text):
        import random

        import numpy as np

        torch = self.torch
        seed = self.inference["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        started = time.monotonic()
        inputs = self.processor.encode_vqa([str(image_path)], prompt_text, device=self.device)
        inputs["mm_token_type_ids"] = (inputs["input_ids"] == self.image_token_id).long()
        length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.inference["max_new_tokens"],
                do_sample=False,
                num_beams=1,
            )
        tokens = output[0, length:].tolist()
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        torch.cuda.synchronize(self.device)
        # Keep the complete generated answer. Do not strip reasoning, repair JSON,
        # clamp weights, or convert an incompatible answer into a successful call.
        return {
            "raw_model_output": raw,
            "input_tokens": length,
            "output_tokens": len(tokens),
            "output_token_ids": tokens,
            "generation_elapsed_s": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
        }

"""Download one pinned model into the Hugging Face cache, with no generation."""

import argparse
import os
from pathlib import Path

from .models import MODELS, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    name = parser.parse_args().model
    cache = os.environ.setdefault("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub"))
    try:
        print(snapshot(name))
        return
    except (FileNotFoundError, ValueError):
        pass
    from huggingface_hub import snapshot_download

    repo, revision, _ = MODELS[name]
    patterns = ["*.json", "*.txt", "*.model", "*.jinja", "*.safetensors", "*.tiktoken"]
    if name == "phi4":
        patterns.append("*.py")
    snapshot_download(repo, revision=revision, cache_dir=cache, allow_patterns=patterns)
    print(snapshot(name))


if __name__ == "__main__":
    main()

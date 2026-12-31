# Cross-stage metamorphic testing for VLM-guided driving

CSMT tests how a vision-language model's driving recommendation affects trajectory selection. The model identifies a visual cue and recommends clearance (C), progress (P) or smoothness (S). Given that cue, it assigns seven cost weights for each priority. A deterministic scorer chooses among eight fixed trajectories.

DA-CSMT checks whether other recommendations or other reachable trajectories could have changed a test outcome.

## Try it on CPU

Run these commands from the repository root on Linux with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/analysis.txt pytest
python -m csmt demo
python -m pytest -q
```

In the synthetic example, both runs recommend clearance and select P1. After rephrasing, progress and smoothness both select P3. The final trajectory stays the same, yet two of the six priority switches lose their expected gain.

## Replay a study

The [input guide](docs/inputs.md) describes the driving measurements, archived decisions and evaluation roster. The repository contains code and synthetic tests. Driving data, model responses and checkpoints are external inputs.

```bash
python -m csmt analyze data --references data/pairwise.csv \
  --evaluation data/evaluation.csv --out reports/results.json
```

The replay checks reachability, validates the links between stages and recomputes the winning trajectory from each weight vector. It writes a new JSON report. The default comparison requires all four models. Use `--models qwen35` to analyse one model.

| Report section | Outputs |
| --- | --- |
| `calibration` | Development percentiles and the number of scenes with at least one passing triple at each margin |
| `RQ1` | Hidden changes under each rephrasing and the subset missed by METAL, trajectory consistency and MeTMaP |
| `RQ2` | Agreement between predicted and recorded gains for each switch and for all six together |
| `RQ3` | Request selection on development plans, recorded pass counts on evaluation sites and paired confidence intervals |
| `RQ4` | Degeneracy across all recommendation pairs, attainable passes and the priorities whose selections must change |

The [relations](csmt/relations.py) compare the final trajectory (MR-S), recommended priority (MR-C1), trajectory at each fixed priority (MR-C2) and objective gain on a priority switch (MR-I). A hidden change means MR-S passes while MR-C1 or MR-C2 fails.

## Collect model responses

Use a separate Python 3.11 environment for inference. Collection needs a CUDA GPU with bfloat16 support. The [model adapters](csmt/models.py) specify the checkpoint revisions and decoding settings. Access to Gemma requires accepting the model terms and signing in locally. The Phi-4 loader checks the custom model files against pinned hashes before loading them.

| Model | Command-line name | Dependencies |
| --- | --- | --- |
| [Qwen-Drive-1.0-4B](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | `qwen-drive` | [Qwen and Gemma](environments/qwen-gemma.txt) plus the VQA processor below |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `qwen35` | [Qwen and Gemma](environments/qwen-gemma.txt) |
| [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) | `gemma3` | [Qwen and Gemma](environments/qwen-gemma.txt) |
| [Phi-4 Multimodal Instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | `phi4` | [Phi-4](environments/phi4.txt) in its own environment |

```bash
python -m pip install -r environments/qwen-gemma.txt
# For Qwen-Drive only
python -m pip install --no-deps git+https://github.com/QwenLM/Qwen-Drive-1.0.git@28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0
```

Set `MODEL` for each model in turn. Both splits use the same run directory and globally unique scene IDs. The check processes one image without generating a reply.

```bash
MODEL=qwen35
python -m csmt.fetch "$MODEL"
python -m csmt check inputs/development --model "$MODEL" --stop 1
python -m csmt collect inputs/development --model "$MODEL" --runs runs --references
python -m csmt collect inputs/evaluation --model "$MODEL" --runs runs
```

The joint task crosses two scene questions with seven weight requests and three priorities. The `--references` flag collects the two separate tasks used by MeTMaP. Collection reuses identical requests within a model, task and scene. Repeating a command resumes interrupted work and preserves the first response, including invalid replies. Keep the local response cache private.

After collection, switch back to the CPU environment and replay the cached answers against the driving tables.

```bash
python -m csmt analyze data --runs runs --evaluation data/evaluation.csv \
  --out reports/collected.json
```

The [MIT license](LICENSE) covers the project code. External models and dependencies retain their respective licenses.

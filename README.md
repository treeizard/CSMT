[![CSMT — Cross-stage metamorphic testing for VLM-guided driving](docs/banner.svg)][drive]

**[Download the driving data on Google Drive][drive]** · [CPU demo](#try-it-on-cpu) · [Dataset](#driving-data) · [Input guide](docs/inputs.md)

[drive]: https://drive.google.com/drive/folders/1qvhTXgVrpw8-Z3KB-bzK4E_-eJjInRXX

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

## Driving data

The [Google Drive folder][drive] contains 700 CARLA scenes, 5,600 candidate trajectories and 16,800 recorded drives. Each scene has a camera panorama and eight candidate trajectories.

| Download | Contents |
| --- | --- |
| `development.zip` | 500 scenes at 344 sites for prompt selection |
| `evaluation.zip` | 200 scenes at 75 separate sites for evaluation |
| `trajectory-analysis.zip` | Plan estimates and three recorded drives per trajectory for both splits |

Download either input ZIP to [collect model responses](#collect-model-responses). For both splits, save the two input ZIPs in the repository root and extract them with Python.

```bash
python -m zipfile -e development.zip data
python -m zipfile -e evaluation.zip data
```

The folder also includes `scenes.csv`, `README.txt` and `SHA256SUMS.txt`. Use the commands here for the current CLI. The archive's README describes an earlier version.

## Replay a study

The Drive download supplies the driving data. To replay archived decisions, prepare the [analysis tables](docs/inputs.md) in `tables/`. The model responses, pairwise references and evaluation roster are separate inputs and are not included in the download.

```bash
python -m csmt analyze tables --references tables/pairwise.csv \
  --evaluation tables/evaluation.csv --out reports/results.json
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
python -m csmt check data/development/inputs --model "$MODEL" --stop 1
python -m csmt collect data/development/inputs --model "$MODEL" --runs runs --references
python -m csmt collect data/evaluation/inputs --model "$MODEL" --runs runs
```

The joint task crosses two scene questions with seven weight requests and three priorities. The `--references` flag collects the two separate tasks used by MeTMaP. Collection reuses identical requests within a model, task and scene. Repeating a command resumes interrupted work and preserves the first response, including invalid replies. Keep the local response cache private.

After collection, switch back to the CPU environment and replay the cached answers against the [driving tables and evaluation roster](docs/inputs.md#fresh-responses).

```bash
python -m csmt analyze tables --runs runs --evaluation tables/evaluation.csv \
  --out reports/collected.json
```

The [MIT license](LICENSE) covers the project code. External models and dependencies retain their respective licenses.

<p align="center"><img src="./assets/brand/banner.jpg" alt="DesignWorld, a FineEnvs environment" width="100%"></p>

# 10 · DesignWorld

<p align="center"><img src="https://huggingface.co/FineEnvs/DesignWorld-35B-RL/resolve/main/assets/banner.jpg" alt="DesignWorld" width="100%"></p>

**Can a computer-use agent rebuild a real design in real design software?**

> Built by Hugging Face's [FineEnvs](https://huggingface.co/FineEnvs) team in collaboration with
> [Perpetual Research](https://perpetualresearch.si/designworld/). The real apps run in
> [Daytona](https://www.daytona.io) sandboxes. [Blog](https://perpetualresearch.si/designworld/) ·
> [Collection](https://huggingface.co/collections/FineEnvs/designworld-6b0d2eaea75522cac763304d)

In DesignWorld the agent gets
a target design and its parts (images and copy) and rebuilds it in an editor, through screenshots, mouse and
keyboard (or through tool calls or one page of HTML). On submit the environment reads the editor's own document back
and scores it against the design's layers. The designs are about 2k real templates, adapted from the corpus introduced
with CanvasVAE (Yamaguchi, ICCV 2021).

| Part | What it is |
|---|---|
| [**DesignGym**](envs/designgym) (`envs/designgym`) | The [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment: 8 editors, 3 surfaces (GUI, tools, HTML), one renderer and one reward |
| [**DesignWorldBench**](bench) (`bench/`) | The frozen eval sets and the harness; 420 episodes (30 held-out designs × 14 editors) |
| [**Training**](training) (`training/`) | The SFT (full fine-tune) and RL (TRL GRPO, colocated vLLM) recipes behind DesignWorld-35B |

## The editors

8 editors are open and run from this repo. The six replicas are browser editors modelled on common design tools and
run inside the env server. The two real apps run in [Daytona](https://www.daytona.io) sandboxes that the env server
starts and stops by itself (or locally, with Docker).

| Skin | Editor | Runs in |
|---|---|---|
| `figma` | Figma-style replica | the env server (headless Chromium) |
| `canva` | Canva-style replica | the env server |
| `photoshop` | Photoshop-style replica | the env server |
| `slides` | Google Slides-style replica | the env server |
| `powerpoint` | PowerPoint-style replica | the env server |
| `inkscape` | Inkscape-style replica | the env server |
| `inkscape-desktop` | the real Inkscape, on a Linux desktop | a Daytona sandbox (or Docker) |
| `penpot` | the real Penpot, self-hosted | a Daytona sandbox (or Docker Compose) |

The benchmark also scores 6 more real apps: LibreOffice Impress, LibreOffice Draw, draw.io, Scribus, ONLYOFFICE and
PhotoCraft. Those are **hosted eval only**: their episodes and scores are published, but their app backends are not
part of this repo.

## Quick start

```bash
cd envs/designgym
uv sync --extra dev --extra rollout
uv run designgym pull                        # the task pack, FineEnvs/designworld-tasks
uv run designgym serve --port 8008           # the 6 replicas; playground at http://127.0.0.1:8008/web/

# the real apps too, in Daytona sandboxes the server manages
uv sync --extra daytona
DAYTONA_API_KEY=... DESIGN_CANVAS_APPS=daytona uv run designgym serve --port 8008

# a scripted check of a running server (expert replays score 1.0, an empty canvas 0)
uv run python -m designgym.verify_server --server http://127.0.0.1:8008
```

Or use the hosted server, [FineEnvs/designworld-env](https://huggingface.co/spaces/FineEnvs/designworld-env), from
any OpenEnv client. To evaluate a model on the 8 open editors, see [`bench/`](bench).

## Results

DesignWorld-35B is Qwen3.6-35B-A3B, fully fine-tuned on DesignWorld-SFT and then trained with GRPO in the six
replicas only. Scores are the mean reward × 100 on DesignWorldBench: 30 held-out designs in all 14 editors.

| Model | DesignWorld-Bench (200-screenshot history, 30 min) |
|---|---:|
| Qwen3.6-35B-A3B (base) | 4.1 |
| DesignWorld-35B-SFT | 35.6 |
| DesignWorld-35B-RL | **41.7** |

RL ran in the replicas only, and it still helps in the real apps: on 30 held-out designs × 8 real apps the RL model
gains **+5.3** over the SFT model (95% CI +3.0 to +7.9).

## On the Hub

| What | Where |
|---|---|
| The env server and playground (Space) | [FineEnvs/designworld-env](https://huggingface.co/spaces/FineEnvs/designworld-env) |
| The task pack (about 2k designs) | [FineEnvs/designworld-tasks](https://huggingface.co/datasets/FineEnvs/designworld-tasks) |
| SFT data | [perpetual-research/designworld-sft](https://huggingface.co/datasets/perpetual-research/designworld-sft) |
| The benchmark: 420 tasks and every model's scores | [perpetual-research/designworld-bench](https://huggingface.co/datasets/perpetual-research/designworld-bench) |
| Browse episodes and traces | [FineEnvs/designworld-explorer](https://huggingface.co/spaces/FineEnvs/designworld-explorer) |
| SFT model (full fine-tune) | [FineEnvs/DesignWorld-35B-SFT](https://huggingface.co/FineEnvs/DesignWorld-35B-SFT) |
| RL model | [FineEnvs/DesignWorld-35B-RL](https://huggingface.co/FineEnvs/DesignWorld-35B-RL) |
| Project page | [perpetualresearch.si/designworld](https://perpetualresearch.si/designworld/) |

## Credits

- **[Daytona](https://www.daytona.io)** runs the real apps: every Inkscape desktop and Penpot server in the
  recordings, the benchmark and the hosted env is a Daytona sandbox.
- The designs come from the dataset released with CanvasVAE: Kota Yamaguchi, *CanvasVAE: Learning to Generate Vector
  Graphic Documents*, ICCV 2021 (CDLA-Permissive-2.0; templates © VistaCreate). See
  [`envs/designgym/NOTICE.md`](envs/designgym/NOTICE.md).
- [Penpot](https://penpot.app) and [Inkscape](https://inkscape.org) are open-source projects; DesignGym runs their
  upstream releases.

Code: Apache-2.0. Data: see [`NOTICE.md`](envs/designgym/NOTICE.md).

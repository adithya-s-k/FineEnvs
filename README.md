<div align="center">

<img src="./assets/banner.png" alt="FineEnvs — open source RL environments for training LLM agents" width="100%">

<h1>FineEnvs</h1>

<h3>Open source RL environments for LLM agents</h3>

<p><b>Build&nbsp; ·&nbsp; Deploy&nbsp; ·&nbsp; Train&nbsp; ·&nbsp; Eval&nbsp; — end to end, reproducible, in the open.</b></p>

<a href="https://huggingface.co/FineEnvs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FineEnvs-FFD21E?style=for-the-badge&labelColor=1a1a1a" alt="FineEnvs on Hugging Face" height="32"></a>
<a href="https://huggingface.co/spaces/AdithyaSK/rl-environments-guide"><img src="https://img.shields.io/badge/%F0%9F%93%96-Read%20the%20Guide-4F46E5?style=for-the-badge&labelColor=1a1a1a" alt="The ultimate guide to RL environments" height="32"></a>
<a href="https://github.com/adithya-s-k/FineEnvs/stargazers"><img src="https://img.shields.io/github/stars/adithya-s-k/FineEnvs?style=for-the-badge&labelColor=1a1a1a&color=FFD21E" alt="GitHub stars" height="32"></a>
<a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-3B82F6?style=for-the-badge&labelColor=1a1a1a" alt="Apache 2.0 license" height="32"></a>

</div>

---

## Why this exists

The RL environment ecosystem is moving *fast*. New frameworks land every few weeks, each with its own
vocabulary for the same handful of ideas, and most of what's written about them is either a launch post
or a spec. Meanwhile the actual bottleneck in RL for LLMs has quietly shifted: the algorithm isn't the
hard part any more — **the environment is.**

So we're building the resource we wanted. Open source, end to end, and reproducible: how to *design* an
environment, how to *build* it, how to *deploy* it, how to *train* against it, and how to *scale* it to
thousands of concurrent sessions. Real code you can run, not diagrams of code someone else ran.

Every environment here works. Every rollout has been executed. Every training curve came from a job you
can launch yourself, in one command, without a GPU of your own.

**Where things live:** source, recipes and notebooks in this repo · environments, datasets, models and
demos on **[🤗 huggingface.co/FineEnvs](https://huggingface.co/FineEnvs)**.

---

## Projects

Each numbered folder is a **self-contained, end-to-end project** — its own environments, notebooks,
results and README, plus the Hub repos it owns. They read in order but stand alone.

<!-- BEGIN:projects -->
| | # | Project | What you get | Envs | Frameworks | Deployed | Status |
|:--:|---|---|---|:--:|:--:|:--:|---|
| <a href="./00-environments-101/"><img src="./00-environments-101/assets/brand/icon-256.png" alt="" width="48"></a> | **00** | **[RL Environments 101](./00-environments-101/)** | Three environments, six frameworks, side by side. | 3 | 6 | 8 | ✅ stable |
| <a href="./01-latex-ocr/"><img src="./01-latex-ocr/assets/brand/icon-256.png" alt="" width="48"></a> | **01** | **[LaTeX OCR](./01-latex-ocr/)** | Train Qwen3-VL-2B to read math images into LaTeX, with a verifiable reward. | 1 | 1 | 1 | ✅ stable |
| <a href="./02-watercolour/"><img src="./02-watercolour/assets/brand/icon-256.png" alt="" width="48"></a> | **02** | **[Watercolour](./02-watercolour/)** | Train Qwen3.5-35B-A3B to paint watercolours by writing p5.brush sketches, rewarded by an aesthetic preference model. | 1 | 1 | 0 | ✅ trained |
| <a href="./03-geoguesser/"><img src="./03-geoguesser/assets/brand/icon-256.png" alt="" width="48"></a> | **03** | **[GeoGuesser](./03-geoguesser/)** | Drop a VLM at a random street corner on Earth and score it on kilometres of error. | 1 | 1 | 1 | ✅ stable |
| <a href="./04-smoldataenvs/"><img src="./04-smoldataenvs/assets/brand/icon-256.png" alt="" width="48"></a> | **04** | **[SmolDataEnvs](./04-smoldataenvs/)** | Data-analysis tasks, verified SFT traces and a single-turn GRPO tutorial on HF Jobs. | 1 | 1 | 0 | ✅ stable |
| <a href="./05-multi-harness-rl/"><img src="./05-multi-harness-rl/assets/brand/icon-256.png" alt="" width="48"></a> | **05** | **[SmolDataEnvs: multi-harness RL](./05-multi-harness-rl/)** | Train on SmolDataEnvs with SETA, native OpenCode or Harbor, using HF Jobs or Slurm. | 3 | 1 | 0 | ✅ trained |
| <a href="./06-multilingual/"><img src="./06-multilingual/assets/brand/icon-256.png" alt="" width="48"></a> | **06** | **[Multilingual](./06-multilingual/)** | Document OCR over a million pages in 22 languages and speech recognition over 102, each behind one OpenEnv server, and Gemma 4 trained to read and hear Kannada. | 2 | 1 | 2 | ✅ trained |
| <a href="./07-simulation-environments/portsim-v1/"><img src="./07-simulation-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **07** | **[PortSimEnv v1](./07-simulation-environments/portsim-v1/)**<br><sub>by [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub><br><sub>`agentenv` port by [Edgar Arakelyan](https://github.com/earakely-scale) (Scale AI)</sub> | Re-plan a broken week of container-ship dockings at the Port of Barcelona, graded against a proven optimum. | 1 | 2 | 1 | ✅ stable |
| <a href="./07-simulation-environments/portsim-live/"><img src="./07-simulation-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **07** | **[PortSimEnv v2–v5: live, marine, wind and lines](./07-simulation-environments/portsim-live/)**<br><sub>by [Edgar Arakelyan](https://github.com/earakely-scale) (Scale AI)</sub> | Run a Port of Barcelona quay through a week as it unfolds, with live news, pilots and tugs, real wind and shipping lines that answer back. | 1 | 1 | 0 | ✅ stable |
| <a href="./07-simulation-environments/airopsenv/"><img src="./07-simulation-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **07** | **[AirOpsEnv v1–v3: the storm day, the ops control center and its passengers](./07-simulation-environments/airopsenv/)**<br><sub>by [Edgar Arakelyan](https://github.com/earakely-scale) (Scale AI)</sub> | Run JetBlue through a real storm day, from one hub's desk to the whole network's control center, where two desks talk, then three with the passengers on board. | 1 | 1 | 0 | ✅ stable |
| <a href="./08-math-environments/openai-math/"><img src="./08-math-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **08** | **[openai/math: research-level Lean proofs](./08-math-environments/openai-math/)**<br><sub>by [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub> | OpenAI's Comparator challenges as Harbor tasks: prove a research result in Lean 4, graded by Comparator in a separate sandbox. | 1 | 1 | 0 | ✅ stable |
| <a href="./08-math-environments/fineproof/"><img src="./08-math-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **08** | **[FineProofEnvs: olympiad proofs with a rubric judge](./08-math-environments/fineproof/)**<br><sub>by [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub> | Write a natural-language proof of an olympiad problem; an LLM judge grades it 0–7 against the problem's rubric, as in the QED-Nano recipe. | 1 | 1 | 0 | ✅ trained |
| <a href="./08-math-environments/scott-wu-math/"><img src="./08-math-environments/assets/brand/icon-256.png" alt="" width="48"></a> | **08** | **[Scott Wu Math: the card game](./08-math-environments/scott-wu-math/)**<br><sub>by [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub> | Make the target from every card once with + − × ÷: the 24 game, then the current year from eight cards, then any four-digit number from nine. | 1 | 1 | 1 | ✅ stable |
| <a href="./09-retroenv/"><img src="./09-retroenv/assets/brand/icon-256.png" alt="" width="48"></a> | **09** | **[RetroEnv](./09-retroenv/)**<br><sub>by [Anindyadeep Sannigrahi](https://github.com/Anindyadeep), [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub> | Plan retrosyntheses back to purchasable molecules, scored step by step against a frozen reaction library, and Qwen3.8-27B trained to do it. | 1 | 1 | 1 | ✅ trained |
| <a href="./10-design-world/"><img src="./10-design-world/assets/brand/icon-256.png" alt="" width="48"></a> | **10** | **[DesignWorld](./10-design-world/)**<br><sub>by [Adithya S Kolavi](https://github.com/adithya-s-k) (Hugging Face)</sub> | Rebuild real graphic designs by computer use in six replica editors and the real Inkscape and Penpot (on Daytona), and Qwen3.6-35B-A3B trained to do it: 4.1 → 35.6 (SFT) → 41.7 (RL), 200-screenshot protocol. | 1 | 1 | 1 | ✅ trained |
<!-- END:projects -->

<sub>Generated from each project's `project.yaml` by `tools/build_index.py`. Adding a project means
editing that manifest, not this table.</sub>

### <img src="./00-environments-101/assets/brand/icon-256.png" alt="" height="30" align="center"> [00 · RL Environments 101](./00-environments-101/) &nbsp;<sub>3 environments · 6 frameworks · 8 live Spaces</sub>

**One env, six ways.** Three environments, each implemented six times — same logic, six framework
dialects. Diff any two `server.py` files and the differences *are* the lesson.

| Environment | Turns | Tools | Backend |
|---|---|---|---|
| [**Jupyter agent**](./00-environments-101/envs/jupyter/) | multi | 4 | E2B sandbox, real code execution |
| [**Wordle**](./00-environments-101/envs/wordle/) | multi | 1 | pure Python, no backend |
| [**Desktop**](./00-environments-101/envs/desktop/) | multi | 19 | E2B Desktop, vision-driven |

Across `openenv` · `ors` · `nemo_gym` · `verifiers` · `skyrl_gym` · `gem` — 18 implementations, 8 of
them deployed as Spaces you can hit right now.

### <img src="./01-latex-ocr/assets/brand/icon-256.png" alt="" height="30" align="center"> [01 · LaTeX OCR](./01-latex-ocr/) &nbsp;<sub>train a VLM against a served reward</sub>

**The full loop.** Project 00 shows you what an environment *is*; this one takes a single environment
all the way to a trained model.

Qwen3-VL-2B learns to read rendered math into LaTeX with GRPO, scored by a reward served from a live
[OpenEnv Space](https://huggingface.co/spaces/FineEnvs/latex-ocr-env). The scorer compares normalized
LaTeX using edit distance and exact match, with a guard against padded completions. Runs on a
GPU you spin up in [one command](#quickstart); no cluster, no local GPU. The [environment source](./01-latex-ocr/envs/latex_ocr/),
[notebook](./01-latex-ocr/notebooks/01_latex_ocr_grpo.ipynb), and
[HF Jobs scripts](./01-latex-ocr/train/) live together with reproducible smoke tests.
Browse the [LaTeX OCR collection](https://huggingface.co/collections/FineEnvs/latex-ocr-6aa7ed8498b3ffd222ad1c8c) for the environment, model, dashboards, and run data.

### <img src="./02-watercolour/assets/brand/icon-256.png" alt="" height="30" align="center"> [02 · Watercolour](./02-watercolour/) &nbsp;<sub>train against an aesthetic reward</sub>

**RL over taste.** Project 01 trains against a verifiable reward. This one asks what happens when
there is no correct answer at all.

Qwen3.5-35B-A3B learns to paint watercolours by writing
[p5.brush](https://github.com/acamposuribe/p5.brush) sketches. Headless Chromium renders each sketch,
and the render is scored by an aesthetic preference model plus a VLM judge comparing it against a
hand-rated reference pool, so the reward is somebody's taste. Three reward mixes trained and
compared, every artifact published, and the full story in
[the blog post](https://huggingface.co/blog/train-to-paint-with-code).

### <img src="./03-geoguesser/assets/brand/icon-256.png" alt="" height="30" align="center"> [03 · GeoGuesser](./03-geoguesser/) &nbsp;<sub>train a VLM to place itself on Earth</sub>

**A game as an environment.** Projects 01 and 02 score one shot. This one is multi-turn: the agent
looks around, walks down the road, zooms on a sign, pins a candidate, and commits.

Qwen3.5-4B learns visual geolocation with GRPO against a
[playable OpenEnv Space](https://huggingface.co/spaces/FineEnvs/geoguesser-env) serving real
Mapillary panoramas, scored on kilometres of error. It ends up ahead of `gpt-5.4-mini` and
`claude-haiku-4.5` on a 200-task held-out split and behind only `claude-sonnet-5`, for about $100.
Ten hours on four A100s, or one GPU if you are in no hurry. Three training runs, the reward
redesigned once, and every measurement bug written down in
[the article](https://huggingface.co/spaces/FineEnvs/geoguesser-article).

### <img src="./04-smoldataenvs/assets/brand/icon-256.png" alt="" height="30" align="center"> [04 · SmolDataEnvs](./04-smoldataenvs/) &nbsp;<sub>5.5K+ RL tasks in code and data science</sub>

**A dataset, not a single run.** The first three projects each train one model against one
environment. This one ships the environments: **5,394 verified data-analysis tasks** built from real
Kaggle notebooks, where the agent gets a sandbox with the tables in it and has to compute the answer.

Grading is an exact comparison against a known answer — numeric tolerances, list normalisation,
symbolic equivalence — so **no LLM sits in the reward path**. Every task had to be solved in a live
sandbox before it was let in, which means a zero says something about your model rather than about
the task. Three ways in: [flat rows](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs) with a
bundled grader, [4,677 verified trajectories](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-sft)
to fine-tune on, and three
[Harbor suites](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-train) you can serve
straight into a trainer. A notebook takes you from one task to a trained small model in a sitting.

Browse the tasks in the
[Harbor Visualiser](https://huggingface.co/spaces/HuggingFaceH4/harbor-visualiser?dataset=FineEnvs/SmolDataEnvs-harbor-train),
or the whole [SmolDataEnvs collection](https://huggingface.co/collections/FineEnvs/smoldataenvs).

### <img src="./05-multi-harness-rl/assets/brand/icon-256.png" alt="" height="30" align="center"> [05 · SmolDataEnvs: multi-harness RL](./05-multi-harness-rl/) &nbsp;<sub>one model, three ways to run the tool loop</sub>

**Same tasks, different harness.** Project 04 ships the tasks. This one trains on them while changing
who runs the agent loop: TRL calling Python tools directly, native OpenCode in a sandbox, or Harbor
rotating OpenCode, Claude Code, Codex and Mini-SWE-Agent.

Three readable TRL scripts train LFM2.5-2.6B or Qwen3.5-2B on HF Jobs or Slurm, with a fixed pass@1
evaluation in every harness. [The article](https://huggingface.co/spaces/FineEnvs/multi-harness-rl)
walks through the experiments, and the
[collection](https://huggingface.co/collections/FineEnvs/smoldataenvs-multi-harness-rl-6abdfaaa8d74dacd481d5212)
holds the Spaces, datasets and trained models.

### <img src="./06-multilingual/assets/brand/icon-256.png" alt="" height="30" align="center"> [06 · Multilingual](./06-multilingual/) &nbsp;<sub>reading and hearing many languages, two servers</sub>

**Two corpora as environments.** [`ocr/`](./06-multilingual/ocr/) serves a million scanned pages in
22 languages from a bucket as 11 million tasks, with Sarvam Indic OCR Bench beside them as evaluation
splits. [`asr/`](./06-multilingual/asr/) serves all of FLEURS, 102 languages of read speech. Both play
in the browser.

Gemma 4 E4B was trained on Kannada in each. Reading, it makes 16% fewer character errors on the
benchmark's Kannada slice, mostly by learning to stay in the script. Hearing, it makes 45% fewer on
clips it never saw, but only once the trainer actually fed it the audio: TRL drops audio from the
forward pass its loss comes from, and the project shows the fix and the numbers. Part of the
[Multilingual Multimodal Envs](https://huggingface.co/collections/FineEnvs/multilingual-multimodal-envs-6ac0c27c137f93e0799603e4) collection.

### <img src="./07-simulation-environments/assets/brand/icon-256.png" alt="" height="30" align="center"> [07 · Simulation environments](./07-simulation-environments/) &nbsp;<sub>a catalog of simulation environments and their evals</sub>

**Real-world work as an environment.** Each environment rebuilds one real job from the records it leaves
behind and grades the agent once, deterministically, against an answer that can be proven best. The
[catalog](./07-simulation-environments/) credits every author and gives each environment an eval card in
the same format.

- **[PortSimEnv v1](./07-simulation-environments/portsim-v1/).** The agent re-plans a broken week of
  container-ship dockings at the Port of Barcelona, built from the port's real 2024 records. It has
  three tools, and its plan is graded against the optimum CP-SAT proves. GPT-6.1 Sol leads the six-model
  eval at 0.888. Play it in the [Space](https://huggingface.co/spaces/FineEnvs/PortSimEnv), watch every
  eval rollout [in 3D](https://huggingface.co/spaces/FineEnvs/PortSimEnv-Eval), or run it on
  [AgentEnv](./07-simulation-environments/portsim-v1/envs/berth_planning/agentenv/).
- **[PortSimEnv v2–v5](./07-simulation-environments/portsim-live/)**, by Edgar Arakelyan (Scale AI), on
  [AgentEnv](https://github.com/scaleapi/agentenv-framework). The same weeks play out watch by watch: live
  news and freezes (v2), pilots and tugs (v3), real wind and forecasts (v4), and shipping lines that
  answer back (v5). Over 60 weeks Claude Opus 5.5 and GPT-6 Astra lead at 0.857 and 0.851, and
  Qwen3.8-27B finds a valid plan in 1 of 60. Every run replays in the
  [Space](https://huggingface.co/spaces/earakely-scale/PortSimEnv-AgentEnv), and
  [the article's chapter](https://fineenvs-simulation-rl-environments.hf.space/#the-live-port-portsimenv-v2v5) walks through each version.

Everything is in the [Simulation RL Envs collection](https://huggingface.co/collections/FineEnvs/simulation-rl-envs-6ac4eca150bd4b91790e2540),
and [the article](https://huggingface.co/spaces/FineEnvs/simulation-rl-environments) covers all of it.
Built a simulation environment? [Add it to the catalog](./07-simulation-environments/#add-your-environment).

### <img src="./08-math-environments/assets/brand/icon-256.png" alt="" height="30" align="center"> [08 · Math environments](./08-math-environments/) &nbsp;<sub>from mental arithmetic to research-level proofs</sub>

**Three ways to grade maths.** A catalog of math environments, each explicit about how it grades:
- [Scott Wu Math](./08-math-environments/scott-wu-math/) checks one arithmetic expression exactly.
- [openai/math](./08-math-environments/openai-math/) accepts only a Lean 4 proof that the kernel checks against the
  exact statement.
- [FineProofEnvs](./08-math-environments/fineproof/) has gpt-oss-20b grade a plain-language olympiad proof 0–7
  against its rubric, the reward QED-Nano trained with.

Qwen3.5-2B, trained with RL from the base model on FineProofEnvs, went from 0.217 to 0.407 on held-out proofs in 500
updates. A gpt-oss-120b regrade sees 0.259 → 0.464. All of it ran on Hugging Face: Jobs, Sandboxes, Inference
Providers and a bucket. Reading the proofs shows new key ideas, and also that both judges forgive contradictions
around a correct argument. The [blog post](https://huggingface.co/blog/FineEnvs/fineproofenvs-rl-2b-prover) tells the story. The model, the tasks, every eval attempt and the training logs are in the
[Math Environments collection](https://huggingface.co/collections/FineEnvs/math-environments-6af40312bf237e3c32912840).

### <img src="./09-retroenv/assets/brand/icon-256.png" alt="" height="30" align="center"> [09 · RetroEnv](./09-retroenv/) &nbsp;<sub>plan a synthesis back to molecules you can buy</sub>

**A verifier that does not hold the answer.** Given a target molecule, the agent works backwards
through nine tools until every leaf is something a supplier sells. Each proposed reaction is checked
against a frozen library of real reactions and templates, and each leaf against a 102,915-item stock
list — so any route that holds up chemically counts, including one no chemist has published.
Matching the patent route only adds a bonus.

Qwen3.8-27B trained on it with GRPO went from 0.118 to **0.338 pass@1** on the held-out set, hard
tier 0.035 → 0.18. On the thirty tasks the [13-model board](./09-retroenv/results/core30-board.md)
uses — where Sonnet 5.5 scores 0.400 and the untrained Qwen 0.100 — it solves 14 on first attempt
against the base model's 4. Both mixed-pool runs peak and then decline, and
[`results/`](./09-retroenv/results) says so. Every rollout is readable in
[retroenv-rollouts](https://huggingface.co/spaces/FineEnvs/retroenv-rollouts): the route trees drawn
with RDKit, the reward breakdown, and all fifteen models side by side on the same molecule. Models,
adapters, datasets and 174 GB of runs are in the
[RetroEnv collection](https://huggingface.co/collections/FineEnvs/retroenv-6b0584ffc015c651084dc6ea).

### <img src="./10-design-world/assets/brand/icon-256.png" alt="" height="30" align="center"> [10 · DesignWorld](./10-design-world/) &nbsp;<sub>rebuild a real design in a real editor</sub>

**Computer use on design software, scored on the layers.** The agent gets a target design and its parts and rebuilds
it by mouse and keyboard in one of eight editors: six browser replicas of common design tools, and the real Inkscape
and Penpot, run in [Daytona](https://www.daytona.io) sandboxes. On submit the env reads the editor's own document
back and scores it against the design's layers. About 2k designs, adapted from the corpus introduced with CanvasVAE (Yamaguchi, ICCV 2021).

Qwen3.6-35B-A3B fully fine-tuned and then trained with GRPO in the replicas goes from 4.1 to 35.6 (SFT) to **41.7**
(RL) on 30 held-out designs across 14 editors, with the 200-screenshot history it was trained on; RL trained only in the replicas still adds +5.3 in the real apps. The env runs at
[FineEnvs/designworld-env](https://huggingface.co/spaces/FineEnvs/designworld-env); models, data and the benchmark
are in the [DesignWorld collection](https://huggingface.co/collections/FineEnvs/designworld-6b0d2eaea75522cac763304d)
and linked from the [project README](./10-design-world/).

> **More coming.** Each new project is another end-to-end recipe: an environment, a training run, and
> the artifacts on the Hub. [Proposals and contributions welcome →](./CONTRIBUTING.md)

## Tooling

Apps for exploring and evaluating RL environments, in [`tooling/`](./tooling/):

- **[HF RL Explorer](./tooling/hf-rl-explorer/)** ([Space](https://huggingface.co/spaces/FineEnvs/RL-Explorer)):
  every RL environment on the Hub in one place (Harbor datasets, OpenEnv Spaces, NeMo Gym, Verifiers, verl and
  SkyRL, MiMo), what each task asks and how it is graded, and agent rollouts on any of them, graded and compared.
- **[MiMo RL Environment Explorer](./tooling/mimo-rl-explorer/)**
  ([Space](https://huggingface.co/spaces/FineEnvs/MiMo-RL-Envs-Explorer)): the 7,780 MiMo-V2.6-RL environments,
  rollouts on MiMo's own harness, and `mimo_harbor`, their conversion to Harbor datasets.

---

## Articles &amp; talks

Long-form writing and conference talks. Sources live in [`content/`](./content/); each one ships to the
Hub as a Space.

<table>
<tr>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/FineEnvs/geoguesser-article"><img src="./assets/content/geoguesser.png" alt="How to turn a game into an RL environment: the technical intuition"></a>

#### [How to turn a game into an RL environment](https://huggingface.co/spaces/FineEnvs/geoguesser-article)

![Article](https://img.shields.io/badge/-article-4F46E5) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

The technical intuition, worked end to end: curating the data, designing the environment, shipping it
with OpenEnv, and training a 4B against it with TRL until it outscored `gpt-5.4-mini` at GeoGuessr.

<sub>📂 [`content/articles/geoguesser/`](./content/articles/geoguesser/) · project [`03-geoguesser/`](./03-geoguesser/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/AdithyaSK/rl-environments-guide"><img src="./assets/content/guide.png" alt="The ultimate guide to RL environments: building and scaling them in the LLM era"></a>

#### [The Ultimate Guide to RL Environments](https://huggingface.co/spaces/AdithyaSK/rl-environments-guide)

![Article](https://img.shields.io/badge/-article-4F46E5) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

Building and scaling RL environments in the LLM era — how frameworks are built, how rewards are
wired, and how they scale to thousands of concurrent sessions.

<sub>📂 [`content/articles/rl-environments-guide/`](./content/articles/rl-environments-guide/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/AdithyaSK/rl-environments-101-slides"><img src="./assets/content/rl-environments-101.png" alt="RL Environments 101 — from what is an env to training your own"></a>

#### [RL Environments 101](https://huggingface.co/spaces/AdithyaSK/rl-environments-101-slides)

![Talk](https://img.shields.io/badge/-talk-10B981) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

From "what is an env?" to training your own. RL fundamentals → environment anatomy → OpenEnv →
training with TRL. The original 30-minute talk.

<sub>📂 [`content/slides/rl-environments-101/`](./content/slides/rl-environments-101/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/AdithyaSK/scaling-rl-for-llms-amd-ai-dev-day"><img src="./assets/content/scaling-rl.png" alt="Scaling RL for LLMs — RL environments and RL training, AMD AI Dev Day"></a>

#### [Scaling RL for LLMs](https://huggingface.co/spaces/AdithyaSK/scaling-rl-for-llms-amd-ai-dev-day)

![Talk](https://img.shields.io/badge/-talk-10B981) ![Live](https://img.shields.io/badge/-live%20space-FFD21E) ![AMD AI Dev Day](https://img.shields.io/badge/-AMD%20AI%20Dev%20Day-ED1C24)

What an environment actually is, how reward hacking happens, and how to build and train against your
own. The 20-minute cut, for AMD AI Dev Day.

<sub>📂 [`content/slides/scaling-rl-amd/`](./content/slides/scaling-rl-amd/)</sub>

</td>
</tr>
<tr>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/AdithyaSK/multi-harness-training-slides"><img src="./assets/content/multi-harness-training.png" alt="Multi-Harness Training — OpenEnv and Harbor"></a>

#### [Multi-Harness Training](https://huggingface.co/spaces/AdithyaSK/multi-harness-training-slides)

![Talk](https://img.shields.io/badge/-talk-10B981) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

OpenEnv × Harbor — why an environment's failure model decides whether it can be trained against:
in-process agent loops vs. an HTTP boundary, and what it takes to capture trainable tokens.

<sub>📂 [`content/slides/multi-harness-training/`](./content/slides/multi-harness-training/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/FineEnvs/multi-harness-rl"><img src="./05-multi-harness-rl/assets/banner.svg" alt="The ultimate guide to multi-harness RL"></a>

#### [The Ultimate Guide to Multi-Harness RL](https://huggingface.co/spaces/FineEnvs/multi-harness-rl)

![Article](https://img.shields.io/badge/-article-4F46E5) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

Train open models with RL inside real agent harnesses: one set of data tasks, trained through TRL's own
tools, native OpenCode and Harbor, and evaluated in each.

<sub>📂 [`content/articles/multi-harness-rl/`](./content/articles/multi-harness-rl/) · project [`05-multi-harness-rl/`](./05-multi-harness-rl/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/FineEnvs/simulation-rl-environments"><img src="./07-simulation-environments/portsim-v1/assets/banner.jpg" alt="Simulation RL Environments, part 1: PortSimEnv v1"></a>

#### [Simulation RL Environments](https://huggingface.co/spaces/FineEnvs/simulation-rl-environments)

![Article](https://img.shields.io/badge/-article-4F46E5) ![Live](https://img.shields.io/badge/-live%20space-FFD21E)

Turning real-world work into RL environments. Part 1 builds PortSimEnv from the Port of Barcelona's
2024 records; the community has since added v2–v5 and RailSimEnv.

<sub>📂 [`content/articles/simulation-rl-environments/`](./content/articles/simulation-rl-environments/) · project [`07-simulation-environments/`](./07-simulation-environments/)</sub>

</td>
<td width="25%" valign="top">

<a href="https://huggingface.co/spaces/FineEnvs/multi-harness-rl-slides"><img src="./assets/content/multi-harness-rl-talk.png" alt="Training a coding agent through a harness you did not write"></a>

#### [Training a Coding Agent Through a Harness You Did Not Write](https://huggingface.co/spaces/FineEnvs/multi-harness-rl-slides)

![Talk](https://img.shields.io/badge/-talk-10B981) ![Live](https://img.shields.io/badge/-live%20space-FFD21E) ![Kernel Panic](https://img.shields.io/badge/-Kernel%20Panic%20Madrid-7C3AED)

The multi-harness RL talk: one small model trained with GRPO inside four unmodified coding agents
(OpenCode, Claude Code, Codex, Mini-SWE-Agent), and what changes when you do. PDF and PPTX in the Space.

<sub>📂 [source in the Space](https://huggingface.co/spaces/FineEnvs/multi-harness-rl-slides/tree/main/source) · project [`05-multi-harness-rl/`](./05-multi-harness-rl/)</sub>

</td>
</tr>
<tr>
<td width="25%" valign="top">

<a href="https://huggingface.co/blog/FineEnvs/fineproofenvs-rl-2b-prover"><img src="./assets/content/fineproofenvs-blog.png" alt="FineProofEnvs: RL training a 2B math prover with a custom harness"></a>

#### [FineProofEnvs: RL Training a 2B Math Prover with a Custom Harness](https://huggingface.co/blog/FineEnvs/fineproofenvs-rl-2b-prover)

![Article](https://img.shields.io/badge/-article-4F46E5) ![HF blog](https://img.shields.io/badge/-hf%20blog-FFD21E)

Qwen3.5-2B trained with RL from the base model to write olympiad proofs, through a ~280-line Harbor
harness and all on Hugging Face: 0.22 → 0.41 on held-out proofs.

<sub>📝 [the blog post](https://huggingface.co/blog/FineEnvs/fineproofenvs-rl-2b-prover) · project [`08-math-environments/fineproof/`](./08-math-environments/fineproof/)</sub>

</td>
</tr>
</table>

---

## Quickstart

**Run an environment.** Wordle is pure Python with no external backend — the fastest full rollout:

```bash
git clone https://github.com/adithya-s-k/FineEnvs
cd FineEnvs
cp .env.example .env          # HF_TOKEN, plus E2B_API_KEY for sandbox-backed envs

cd 00-environments-101/envs/wordle/verifiers
uv sync && uv run python rollout.py
```

**Train a model against one.** No GPU, no cluster, no setup — one command spins up a GPU with the
notebooks loaded and prints a JupyterLab URL:

```bash
curl -sSL https://raw.githubusercontent.com/adithya-s-k/FineEnvs/main/tools/jupyter_launch.py | python3 -
```

<sub>Windows (PowerShell): `irm https://raw.githubusercontent.com/adithya-s-k/FineEnvs/main/tools/jupyter_launch.py | python -`. Set `FLAVOR=t4-small` for a cheaper GPU. Track jobs at [huggingface.co/settings/jobs](https://huggingface.co/settings/jobs).</sub>

---

## Build your own environment

Five [SKILL.md](https://github.com/anthropics/skills)-spec agent skills turn a plain-English description
into a runnable RL environment across four frameworks. They work in **any** project — with Claude Code,
Cursor, Codex, OpenCode, Gemini CLI and others.

```bash
npx skills add adithya-s-k/FineEnvs
```

| Skill | What it builds |
|---|---|
| **`rl-env-from-description`** | Orchestrator — interviews you, then ports across all four frameworks |
| `generate-openenv-env` | [OpenEnv](https://github.com/openenv/OpenEnv) (Hugging Face / Meta) — HTTP + MCP |
| `generate-ors-env` | [OpenReward](https://openreward.ai) (ORS) — per-tool-call rewards |
| `generate-verifiers-env` | [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) (Prime Intellect) — in-process + rubrics |
| `generate-nemo-gym-env` | [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) (NVIDIA) — HTTP + post-episode `/verify` |

> *"make me an env where the agent plays connect-four"* — that's the whole interface.

---

## Repository layout

```
FineEnvs/
├── 00-environments-101/     3 environments × 6 frameworks
├── 01-latex-ocr/            train a VLM against a served reward
├── 02-watercolour/          train against an aesthetic reward
├── 03-geoguesser/           a multi-turn game as an environment
├── 04-smoldataenvs/         5.5K+ verified data-analysis tasks
├── 05-multi-harness-rl/     the same tasks trained through TRL, OpenCode and Harbor
├── 06-multilingual/         OCR over 22 languages and ASR over 102, two OpenEnv servers
├── 07-simulation-environments/  a catalog of simulation environments: PortSimEnv v1–v5 and more
├── 08-math-environments/    math environments graded exactly, by Lean, or by a rubric judge
├── 09-retroenv/             retrosynthesis graded against a frozen reaction library
├── 10-design-world/         rebuild real designs by computer use in replica and real design editors
├── content/
│   ├── articles/            long-form sources (Astro → Docker Space)
│   └── slides/              talk decks (Vite → static Space)
├── tooling/
│   ├── hf-rl-explorer/      every RL environment on the Hub, with rollouts (Space + admin)
│   └── mimo-rl-explorer/    the MiMo-V2.6-RL environments, rollouts, Harbor conversion
├── tools/                   launcher, Space deploy, index generation
├── assets/                  brand + content thumbnails
└── .claude/skills/          the five environment-authoring agent skills
```

Inside a project the folders always mean the same thing: `envs/` (implementations, shared logic in
`core/`), `train/` (configs + launch), `notebooks/`, `results/`.

---

## Contributing

**We're actively looking for new end-to-end recipes** — a task, an environment, a training run, and
honest results. Domains we don't cover yet are especially welcome: web browsing, SQL, games,
robotics sims, tool-use over real APIs, long-horizon software engineering.

Half-finished counts. A recipe with real numbers and a gap beats a polished one nobody ran — open an
issue and we'll help you land it. New framework ports, reproductions that *disagree* with ours, and
corrections to the guide are all just as welcome.

See **[CONTRIBUTING.md](./CONTRIBUTING.md)**. The fastest path to a new environment is the
`rl-env-from-description` skill.

## Citation

```bibtex
@misc{fineenvs,
  author = {Kolavi, Adithya S},
  title  = {FineEnvs: Open Source RL Environments for LLM Agents},
  year   = {2026},
  url    = {https://github.com/adithya-s-k/FineEnvs}
}
```

## License

[Apache 2.0](./LICENSE)

<div align="center">
<sub>Built in the open · <a href="https://huggingface.co/FineEnvs">🤗 FineEnvs</a> · <a href="https://huggingface.co/AdithyaSK">@AdithyaSK</a></sub>
</div>

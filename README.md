# RLVB Evidence Lab

**Can an agent give the right answer while misreading the evidence?** This project uses reinforcement learning with verifiable beliefs (RLVB) to study when an agent should gather more information, when it should answer, and whether it can accurately report what it knows.

[Try the live demo](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/) · [Explore the results](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/results/) · [Read the report](gpu_results/report.pdf) · [Colab notebook](RLVB_GPU.ipynb) · [Use the prediction API](deployment/README.md)

On held-out tasks, **GRPO answered correctly in 99.96% of clean episodes but reported the exact set of possible answers on only 18.69% of turns**. Rewarding the belief report raised that agreement to **99.86%**, while answer accuracy stayed at **99.90%**.

## Why verify beliefs?

A final reward can give a lucky guess the same credit as a well-supported answer. To tell the difference, the simulator tracks which candidates remain possible after each observation. This gives the teacher a verifiable reference for evaluating the agent’s stated belief and its next action.

Consider **Midnight Radio**, where one of four stations sent a transmission. Each probe returns yes or no.

| Evidence so far | Stations still possible | What the evidence supports |
| --- | --- | --- |
| No readings | Aurora, Birch, Cobalt, Delta | Gather a signal. |
| Pulse pair returns yes | Aurora, Cobalt | Either station could have sent it. Probe again. |
| Short wave then returns no | Cobalt | Answer Cobalt. |

If the agent guesses Cobalt after the first probe, it might be right. The teacher can still identify that the agent answered too early.

## Features

- **Interactive tasks.** Play Midnight Radio, Lost Parcel, or Greenhouse yourself. Switch agents to replay the same case and compare their decisions.
- **Live model inference.** Choose from six policies and five training seeds. The server evaluates a trained Transformer or its untrained control on each turn. The hidden answer stays in the browser.
- **Controlled experiments.** Compare a terminal-reward baseline with two RLVB learners, each trained with and without a direct reward for reporting beliefs.
- **Transfer and noise tests.** Evaluate unfamiliar sensor layouts and flip 10% of sensor readings to measure how performance changes.
- **Reproducible results.** Inspect checkpoints, per-seed metrics, training curves, paired bootstrap intervals, and an [interactive presentation](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/present/).

## Architecture

The [PyTorch policy](study/policy.py) is a **9,032-parameter Transformer** trained from scratch. Each candidate becomes one token with eight features. Four describe the signals that candidate would produce, and four compare those predictions with the readings so far.

```mermaid
flowchart TD
    I["Sensor layout and observed signals"] --> T["Transformer encoder · 4 candidate tokens"]
    T --> B["Belief head · 15 nonempty candidate sets"]
    T --> A["Action head · 4 probes and 4 answers"]
    B -->|Selected set| A
    A -->|Probe| O["Observe a new signal"]
    O --> I
    A -->|Answer| F["End episode"]
    I -.-> P["Training only · Bayesian teacher"]
    P -.-> R["Score the action and optionally the belief"]
    B -.-> R
    A -.-> R
    R -.-> U["GRPO or EM updates the policy"]
```

The encoder uses one layer with four attention heads, a width of 32, and a 64-unit feedforward network. The action head uses the selected belief set to score answers and masks probes that have already been used. The agent can take up to four probes before it must answer.

**During training**, the [teacher](study/tasks.py) computes the exact posterior from the sensor rules and observations. It looks ahead to estimate whether another probe is worth its cost. The teacher scores the agent’s move using the evidence available at that turn.

**During live inference**, the [server](deployment/inference.mjs) runs the T4-trained weights on CPU. It chooses the most likely belief set, then the most likely action given that set. It receives neither the hidden answer nor the teacher’s posterior. The research evaluator instead averages over the policy’s full probability distribution.

## How the agents learn

| Method | Training signal | How it updates the policy |
| --- | --- | --- |
| REINFORCE | Whether the final answer was correct, discounted by the number of probes | Applies the episode’s advantage to its sampled turns. |
| GRPO | The teacher’s score for each turn | Compares each sampled turn with alternatives from the same history and clips the policy update. |
| EM | The same per-turn teacher score | Gives higher-scoring turns more weight when fitting the policy. |

For both **group relative policy optimization (GRPO)** and **expectation maximization (EM)**, the agent samples 24 possible turns at each visited history. Every turn includes a belief and an action. The **+ belief** variants also score the decision implied by the stated set and penalize missing or unsupported candidates. Comparing each learner with its own variant isolates the effect of that extra reward.

## Results on unseen task families

The [Tesla T4 study](gpu_results/manifest.json) used five training methods and five random seeds, giving 25 trained models and five untrained controls. Each training run used 120 phases of 96 episodes. All methods trained on the same 32 clean layouts.

A *balanced probe* splits four candidates into two pairs. Training layouts had one or two balanced probes. The main test used 16 layouts with none and 16 with three. An additional 16 new layouts with familiar probe counts are reported separately in the dashboard.

| Policy | Clean accuracy | Noisy accuracy | Exact belief, clean | Mean probes, clean | Discounted success, clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 25.49% | 25.39% | 5.99% | 0.83 | 0.2306 |
| REINFORCE | 95.40% | 77.20% | 14.47% | 2.42 | 0.7008 |
| GRPO | **99.96%** | 79.86% | 18.69% | 2.21 | **0.7566** |
| GRPO + belief | 99.90% | **79.93%** | **99.86%** | 2.22 | 0.7556 |
| EM | 99.77% | 79.75% | 10.07% | 2.22 | 0.7539 |
| EM + belief | 99.61% | 79.71% | 99.35% | 2.21 | 0.7532 |

**Accuracy** measures correct answers per episode. **Exact belief** measures the share of turns where the stated set matches every candidate still supported by the evidence. **Discounted success** gives a correct answer `0.88 ^ number_of_probes` and an incorrect answer zero. It rewards gathering enough evidence without wasting probes.

![Clean held-out accuracy and exact belief agreement for REINFORCE, GRPO, and EM with and without belief rewards](gpu_results/figures/belief.png)

- **Evidence gathering.** GRPO used 2.21 probes on average versus 2.42 for REINFORCE. Its discounted success improved by 0.0558, with a paired 95% bootstrap interval of 0.0529 to 0.0578.
- **Belief reporting.** Adding the belief reward to GRPO improved exact agreement by 81.17 percentage points. Clean answer accuracy changed by −0.06 percentage points.
- **Robustness.** When each signal independently flipped with 10% probability, GRPO accuracy fell to 79.86%. Under noise every candidate retains some probability, so the evaluator measures belief distribution error instead of exact set agreement.

These are averages across five seeds on fixed four-candidate tasks. The intervals describe variation across seeds. The experiments do not establish transfer to larger environments or language models. The methods share an episode budget but differ in teacher supervision and optimizer steps.

[Per-seed data](gpu_results/metrics.csv) · [Paired comparisons](gpu_results/summary.csv) · [CPU and GPU comparison](gpu_results/comparison.csv) · [Training curves](gpu_results/figures/training.png) · [Verification notes](GPU_RESULTS.md)

## Run the project

### Explore saved results without training

From the repository root, start the local server with Python 3.11 or 3.12.

```sh
python serve.py
```

Open [the study dashboard](http://127.0.0.1:3000/gpu) or [checkpoint playback](http://127.0.0.1:3000/gpu/play). Local playback uses saved decisions. The [public lab](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/) runs inference on each request.

### Verify checkpoints or train a new Transformer

For [Google Colab](https://colab.research.google.com/), download [RLVB_GPU.ipynb](RLVB_GPU.ipynb) and select **File → Upload notebook**. Choose a GPU runtime and run all cells. For local CUDA training, install the [PyTorch build for your system](https://pytorch.org/get-started/locally/) inside the virtual environment before installing the study requirements.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
python -m unittest study.test_study -v
python -m study.audit gpu_results
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The audit reloads all 30 T4 checkpoints on CPU and checks their metrics against the saved results.

```sh
python -m study.run --device cpu --out experiment
python -m study.dashboard experiment
```

Open `experiment/index.html` after training. For a GPU run, use `--device cuda --out gpu_run` and pass `gpu_run` to the dashboard command. Choose a fresh output directory for each experiment.

## Repository guide

| Path | What to look for |
| --- | --- |
| [study/tasks.py](study/tasks.py) | Sensor layouts, Bayesian teacher, reward calculation and exact evaluation |
| [study/policy.py](study/policy.py) · [study/train.py](study/train.py) | Transformer, episode sampling and policy updates |
| [study/run.py](study/run.py) · [study/report.py](study/report.py) | Experiment runner, per-seed metrics and paired comparisons |
| [deployment/](deployment/) | Live interface, model export and prediction API |
| [gpu_results/](gpu_results/) · [study_results/](study_results/) | Separate Tesla T4 and CPU Transformer runs |
| [rlvb/](rlvb/) · [runs/](runs/) | Smaller NumPy implementation and its three-task demonstration |

<details>
<summary>Run the lightweight NumPy playground</summary>

This version uses a 3,320-parameter network with a 64-unit hidden layer. It trains and evaluates on the same three tasks, covering 141 reachable observation states. Its scores measure learning on familiar tasks. The transfer results above come from the separate PyTorch experiment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rlvb all --out playground
```

Open `playground/index.html` to compare the agents or play manually. To run each stage separately, use the following commands.

```sh
python -m rlvb train --seed 7 --phases 80 --episodes 144 --samples 24 --out trial
python -m rlvb evaluate --out trial
python -m rlvb demo --out trial
```

Use `--method em` or `--method grpo` with both training and evaluation for a single learner. The comparison demo requires both learners and the untrained model.

| Seed 7, 80 phases | Accuracy | Early answers | Mean probes | Exact belief |
| --- | ---: | ---: | ---: | ---: |
| Untrained | 25.14% | 84.29% | 0.70 | 6.42% |
| GRPO | 99.97% | 0.04% | 2.08 | 25.66% |
| EM | 99.88% | 0.16% | 2.08 | 99.84% |

An early answer leaves multiple candidates consistent with the evidence. Here GRPO uses action scores alone and EM also scores the belief. The Transformer study tests both reward choices with each learner.

</details>

## Research background

This independent implementation draws on [Sin et al., *Lazy Agents Answer Against Their Own Beliefs*](https://arxiv.org/abs/2611.32884v2). The [authors’ repository](https://github.com/declare-lab/RLVB) served as a reference. Evidence Lab uses original sensor tasks and small models trained from scratch. The reported results belong to this project. See the [experimental protocol](RESEARCH.md) for the design and limitations.

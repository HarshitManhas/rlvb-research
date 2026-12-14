# Experimental protocol and results

**Tesla T4 results** — See [GPU_RESULTS.md](GPU_RESULTS.md), [the report](gpu_results/report.pdf) and [the interactive GPU study](gpu_results/index.html). The original CPU experiment is preserved below.

## Question

Does a per-turn posterior reward improve the tradeoff between correctness and information cost on unseen sensor layouts? Does directly rewarding belief reports improve the reports, the actions, or both?

This experiment extends the original small NumPy demonstration in this package. Both are independent educational implementations inspired by [Sin et al., arXiv 2611.32884v2](https://arxiv.org/abs/2611.32884v2). The research experiment replaces the fixed task identity with a public signal description and evaluates structural transfer.

## Reproduce the study

**Google Colab** — Upload RLVB_GPU.ipynb using File → Upload notebook. Under Runtime → Change runtime type, select an available free GPU. Run all cells. No Google Drive mount or separate repository is needed. The notebook writes its Python modules into a new temporary directory, checks CUDA before training, records the GPU model, and downloads a ZIP. Save the ZIP before the runtime expires. If no free allocation is available, wait for quota or use local hardware.

**Local NVIDIA machine** — From the extracted project root, create a Python 3.11 or 3.12 virtual environment. Install the CUDA build of PyTorch recommended by [PyTorch](https://pytorch.org/get-started/locally/) for the host. Then run the commands below. The first line installs any missing dependencies.

```sh
python -m pip install -r requirements-study.txt
python -m unittest study.test_study -v
python -m study.run --device cuda --out gpu_run
python -m study.dashboard gpu_run
```

The trainer defaults to CUDA and raises an error if unavailable. A GPU run uses the accelerator for the Transformer, tensor sampling and optimization. NumPy handles the small exact planning and evaluation tables on CPU. For portability checks specify `--device cpu --out cpu_run`. Run folders with existing manifests are protected from overwrites. Inspect the generated index.html for an interactive summary. To inspect Colab results locally, extract the downloaded ZIP and run `python -m study.dashboard path/to/results` from this project.

**Bundled run** — The released results were computed on CPU under Python 3.12.14, NumPy 2.5.5 and PyTorch 2.15.0+cpu. The later Colab T4 run is saved separately under gpu_results. A local CPU-only installation can use `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing the other requirements. Exact floating-point results may differ across devices and versions.

## Design

- Each secret is uniform over four candidates. Four probes are available once each. A fifth decision must answer. Each sensor is a four-bit mask. The simulator returns whether the secret belongs to that mask.
- A balanced probe splits candidates two against two. Other probes separate one candidate from three. Training uses 32 layouts with one or two balanced probes. Sixteen additional layouts use the same counts. Two further panels contain 16 layouts each with zero or three balanced probes. These two families cannot be obtained by permuting candidates, rearranging probes, or reversing yes/no outcomes in a training layout. New layouts in the same family can be structurally equivalent. The fixed layout seed is 314159.
- Training uses only clean signals. Every panel is also evaluated with each probe independently flipped with probability 0.10. No noise indicator is supplied. A Bayesian evaluator uses the true noise model. It does not provide the policy with test labels or the posterior.
- One Transformer block uses width 32, four attention heads, a width-64 feedforward layer and no dropout. The four candidate tokens each contain four signed public sensor entries and four individual signal comparisons, with unread entries set to zero. The model receives no task identifier, secret, cumulative candidate intersection or teacher output. Its subset head scores all 15 nonempty statements. Its conditional action head uses learned membership and set-size coefficients. There are 9,032 trainable parameters.
- Each model sees 120 phases of 96 on-policy episodes. Within a seed, every condition starts from the same parameters. Seeds are 7, 17, 27, 37 and 47. Run comparisons use the final checkpoint. No test-based checkpoint selection is performed. Seed 7 was also used for the initial software pilot.
- REINFORCE uses the discounted terminal outcome, a leave-one-episode-out baseline and one gradient step per batch. GRPO and EM evaluate groups of 24 sampled turns per visited history, with up to two updates and a 0.05 mean joint KL stop after each update. The episode budget is matched. Teacher calls, samples and optimization cost differ. All use AdamW with learning rate 0.002, weight decay 0.001 and gradient norm clipping at 1.
- GRPO uses leave-one-out group advantages with a 20-nat floor relative to the group best and a 0.2 clipped probability ratio. EM uses normalized exponential reward weights. Each learner has an action-only and a joint reward condition. A separate untrained policy provides a reference.
- The training teacher computes the full-horizon expected log value with discount 0.88 and Boltzmann temperature 0.10. It forces an answer once the evidence is unique. Action scores use the log teacher probability floored at −200. Joint reward adds the implied decision score and 0.1 times the sum of coverage and excess-set penalties, with a miss cost of 50. The evaluation oracle instead maximizes expected discounted correctness directly.

## Outcomes

The primary measure is the expected value of a correct answer multiplied by 0.88 to the power of the number of probes. A correct immediate answer scores 1. An incorrect answer always scores zero. All measures integrate the stochastic policy exactly using probability flow over 81 possible observation records per layout. The test distribution gives each held-out family equal weight.

| Method | Clean score | Clean accuracy | Exact belief | Noisy score | Noisy accuracy |
|---|---:|---:|---:|---:|---:|
| Untrained | .2306 | 25.49% | 5.99% | .2298 | 25.39% |
| REINFORCE | .7094 | 96.77% | 11.77% | .5742 | 78.01% |
| GRPO | .7548 | 99.72% | 18.12% | .6071 | 79.73% |
| GRPO + belief | .7551 | 99.94% | 99.81% | .6075 | 79.98% |
| EM | .7538 | 99.70% | 11.35% | .6062 | 79.70% |
| EM + belief | .7529 | 99.56% | 99.41% | .6058 | 79.68% |
| Optimal discounted score | .7644 | — | — | .6152 | — |

GRPO improved clean discounted success over REINFORCE by 0.0454, with a paired seed bootstrap interval of [0.0393, 0.0522]. Adding belief supervision to GRPO improved exact reporting by 81.69 percentage points [79.02, 85.34]. The discounted score difference of 0.0003 [−0.0017, 0.0023] gives little evidence of a corresponding decision benefit. This setup shows how a model can act well while stating an inaccurate belief.

Exact belief is the fraction of visited turns with the correct candidate set, weighted by expected visits. Under nonzero noise, all candidates always retain some mass, so the exact-set metric is omitted. Belief error measures squared Euclidean distance between the exact posterior and the policy's mixture of uniform distributions on its reported sets. Low-confidence answers are commitments below 95% maximum posterior. This threshold can be unattainable with noisy signals.

## Limits and artifacts

The 95% intervals are descriptive percentile intervals from 10,000 bootstrap resamples of five paired seeds, using RNG seed 901. They capture training variation conditional on these specific layout panels. They cannot measure variation across new task generators. The four-candidate space is small and saturates on clean tasks. Public comparison features supply a strong inductive bias. These findings do not establish transfer to language models, arbitrarily large state spaces, or the paper's benchmark suites.

- study/tasks.py generates layouts, training rewards, posteriors and dynamic-programming bounds.
- study/policy.py and study/train.py implement the model, rollout, reward ablations and updates.
- study/run.py records run metadata, checkpoints, training traces and per-seed evaluation.
- study/report.py computes paired comparisons. Recompute with `python -m study.report study_results`.
- study_results contains the manifest, layouts, 30 state dictionaries, 3,000 phase records, 240 evaluation rows and summary intervals. Use `Policy().load_state_dict(torch.load(path, map_location="cpu", weights_only=True))` on a retained model instance to restore its parameters.

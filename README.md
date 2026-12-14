# RLVB · Research and evidence lab

[Live model demo](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/) · [Prediction API](deployment/README.md) · [T4 results](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/results/)

**Tesla T4 results** — See [GPU_RESULTS.md](GPU_RESULTS.md), [the report](gpu_results/report.pdf) and [the interactive GPU study](gpu_results/index.html). The original CPU experiment is preserved below.

## Start with the transfer study

Open **study_results/index.html** for the five-seed CPU results, or read [RESEARCH.md](RESEARCH.md) for the design, limitations and GPU instructions. **RLVB_GPU.ipynb** is a standalone Colab notebook with strict CUDA checks. The optional research package adds PyTorch and needs requirements-study.txt. The original NumPy playground remains available below.

## Three-task playground

An original CPU implementation of reinforcement learning with verifiable beliefs. A small neural agent learns to gather evidence, state which candidates remain possible, and decide when to answer. The only dependency is NumPy. The project includes three original tasks, two training objectives, an exact evaluator, and an interactive demo.

## Try it first

Open **runs/index.html** in a browser. The page works offline with the bundled predictions. If your browser restricts local files, run `python serve.py` from the project directory and visit http://127.0.0.1:3000. Use the local server only with your own project files. Its download button bundles the source and the contents of the default runs folder.

1. Start with Midnight radio and choose **RLVB · EM**. Run a probe. Toggle **Show exact belief** to compare the agent's statement with the evidence.
2. Switch to **RLVB · GRPO** or **Untrained agent**. Switching resets the evidence while preserving the secret. **New case** chooses a different secret.
3. Choose **Play yourself**. Each probe lists the candidates that would return yes. Click a candidate to select it and confirm to end the case.
4. Open **Results** to explore the training curves and the metrics for each task.

The demo takes the most likely belief, then the most likely action conditional on it. The exported page embeds these two choices for every reachable history. The Results view evaluates the full stochastic policy, so greedy playback can differ.

## Build and reproduce

Use Python 3.10 or newer. The bundled results were generated with Python 3.12.14 and NumPy 2.3.5. Run commands from the directory containing this README.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rlvb all --out experiment
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open `experiment/index.html` after training. The default output folder is `runs`. Choose a new folder to keep previous results. No API keys, GPUs, external model weights, or dataset downloads are required.

For separate steps, run these commands in order.

```sh
python -m rlvb train --seed 7 --phases 80 --episodes 144 --samples 24 --out trial
python -m rlvb evaluate --out trial
python -m rlvb demo --out trial
```

For one learner use `--method em` or `--method grpo` on both train and evaluate. The comparison demo needs both learners and the base model from the same training setup. Each learner produces a NumPy checkpoint, a JSON training log, a configuration and a metrics file. Each phase logs the group count, optimizer steps, KL divergence and mean reward. Every fifth phase and the final phase include exact metrics. Rewards differ between learners and should not be compared directly.

## How the experiment works

All tasks have four equally likely secrets and four deterministic yes/no probes. A probe can be used once. An answer ends the episode, so an episode has at most five turns. Midnight radio uses balanced signal splits, Lost parcel mixes broad and narrow tests, and Greenhouse uses individual sensors. These differences change which probe is valuable and how many observations are needed.

For example, a positive Pulse pair on Midnight radio leaves Aurora and Cobalt. A negative Short wave then rules out Aurora. At the first history a lucky guess of Cobalt gets the same low action score regardless of the real secret. At the second history Cobalt is the only supported answer. This is how the process reward separates early guessing from justified commitment.

| File | Responsibility |
| --- | --- |
| `rlvb/worlds.py` | Defines the three tasks, simulator, evidence filtering and public features. Bit 0 represents candidate A, bit 3 represents D. |
| `rlvb/teacher.py` | Uses dynamic programming to value probes and answers. Forms the stop distribution and gives each complete turn a score. |
| `rlvb/model.py` | Implements a 3,320-parameter network, the gradient of the joint log likelihood and Adam in NumPy. |
| `rlvb/train.py` | Collects histories, samples turns, computes GRPO or EM weights, and enforces a phase KL stopping rule. |
| `rlvb/evaluate.py` | Integrates probabilities of all reachable histories and secrets, without Monte Carlo evaluation noise. |
| `rlvb/__main__.py` | Runs the experiment, writes checkpoints, and exports the demo using `demo/template.html`. |
| `tests/test_lab.py` | Checks posterior consistency, teacher probabilities, rewards, gradients, repeatability, learning and checkpoint reloads. |

### Teacher and learner

The teacher filters the uniform prior using the observed probe outcomes. It uses a log answer value of −log(number of possible candidates) for supported answers, and a probe value of log(0.88) plus expected optimal continuation value. The stop probability is a sigmoid of the best answer value minus the best probe value, divided by 0.10. Within each branch a softmax selects the move. A unique candidate forces an answer. Zero-probability moves receive a log score of −200.

The agent inputs are task identity and yes/no observation indicators. Its 64-unit tanh layer predicts one of 15 nonempty candidate sets and then one of eight actions conditional on the selected set. Used probes are masked. A small initial bias favors the matching answer when the statement is a singleton. The policy has no access to the secret, exact posterior, or teacher scores at inference.

Every phase starts with a fixed policy. It gathers episodes, occasionally sampling the teacher's move with probability 0.5 × 0.97^phase. At each visited history it independently samples 24 complete turns from the frozen policy. Both learners update the likelihood of the **whole turn**.

- **GRPO** scores actions by the teacher's log probability. Scores are floored at the group maximum minus 20. Each advantage subtracts the mean score of the other samples at that history. A joint probability ratio with a 0.2 PPO clip controls repeated updates.
- **EM** adds the teacher log score for the statement's implied decision, averaged over ties, and 0.1 times the sum of a coverage log score and an excess-candidate penalty. The miss penalty is 50. A softmax over rewards at each history gives normalized weights for maximum likelihood.

The optimizer takes up to four steps per phase with learning rate 0.012. A phase ends after a step crosses mean KL(old ‖ new) of 0.05 over collected histories. The joint distribution is small enough to compute this divergence exactly.

## Bundled experiment

All values are expectations over uniformly chosen tasks and secrets under each stochastic policy. Exact belief is the fraction of turns where the stated candidate set matches the evidence. Early answers are episodes ending while multiple candidates are still consistent with the evidence.

| Seed 7, 80 phases | Accuracy | Early answers | Mean probes | Exact belief |
| --- | ---: | ---: | ---: | ---: |
| Untrained | 25.14% | 84.29% | 0.70 | 6.42% |
| RLVB · GRPO | 99.97% | 0.04% | 2.08 | 25.66% |
| RLVB · EM | 99.88% | 0.16% | 2.08 | 99.84% |

The action-only agent can choose a useful move even when its stated belief is inaccurate. In this experiment both the learning rule and the reward differ between GRPO and EM, so the comparison cannot isolate the effect of either change. Try a new seed in a separate folder to check stability.

### Scope and attribution

This educational implementation follows the equations and ideas in Sin et al., [Lazy Agents Answer Against Their Own Beliefs](https://arxiv.org/abs/2611.32884v2), especially sections 3.2–3.4 and appendices B and C. The [authors' project](https://github.com/declare-lab/RLVB) served as reference only. All task designs, implementation, illustrations and training artifacts here were created independently for this CPU project.

The original paper studies large vision-language agents. This project uses a finite statement vocabulary, a small network trained from random initialization, Bayes-optimal answer reliability, and full-horizon planning. There is no free-form reasoning generator. Evaluation covers the same three small tasks used in training, with 141 distinct public states across them. The results measure learning on these tasks only. They do not establish transfer or reproduce the paper's benchmark scores.

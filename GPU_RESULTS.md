# T4 experiment

Open **gpu_results/index.html** for the GPU study and **gpu_results/play.html** to try each checkpoint. The original CPU run remains in study_results. The three familiar demonstration layouts illustrate the policy. All formal results come from the fixed panels in layouts.json.

## Main finding

GRPO achieved 99.96% clean accuracy across two held-out families. It named the correct candidate set on 18.69% of turns. Adding a belief reward raised the latter figure to 99.86%, a gain of 81.17 percentage points. Accuracy changed by −0.06 percentage points. Under a 10% independent sensor flip rate both GRPO variants achieved roughly 80% accuracy. See the four-page report for paired intervals, controls and limitations.

## What was verified

The archive rlvb-una1qkki-gpu.zip recorded a Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18 and NumPy 2.4.6. Its six Python modules matched the local source byte for byte. The study used five paired seeds (7, 17, 27, 37, 47), 120 phases and 96 episodes per phase. Each seed produced one untrained control and five trained Transformers.

The GPU checkpoints were evaluated again on CPU. All 240 rows were compared against the uploaded tables. The largest accuracy difference was 0.000561 percentage points. The largest absolute discrepancy across all metrics was 0.0000311 mean probes. The verification script reports the actual maximum error on each metric and flags a deviation above 0.00005. Rebuilding the 468 summary rows from the uploaded metrics reproduced the means, sample standard deviations and bootstrap bounds within 1e-10. Source ZIP SHA-256 is 74a975ec2c54405911275987c73d1469176fcd11b61c9b8a11ee7febd9569e92.

## Reproduction

Run from the extracted project root after installing requirements-study.txt. The following commands use CPU inference on the saved weights. No retraining is necessary.

```sh
python -m study.audit gpu_results
python -m study.playback gpu_results
python -m study.dashboard gpu_results
python -m pip install matplotlib
python -m study.figures
python serve.py
```

Use http://127.0.0.1:3000/gpu to switch between CPU and T4 results. The figures folder contains four charts in both PNG and PDF. The browser presentation also works offline with arrow keys. The report generator is specific to this verified run and uses its written interpretation. For a new run, use the general dashboard generator and reassess the findings.

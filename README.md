# ECE201C Final Project

## Setup (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduction script
```bash
python reproduce.py -batch_scaling -context_scaling -dram_scaling
```
Or run with each flag separately to reproduce the 3 graphs submitted. Each scenario updates a parameter of
either the model or hw config to observe the trend, and compare between SWA and global attention. Each takes about
15 min each (`-dram_scaling` is the quickest). Could also run each as a separate process in parallel for speed up.

```bash
python reproduce.py -dram_scaling & python reproduce.py -batch_scaling & python reproduce.py -context_scaling &
```

Batch size and context (decode) length scaling tests will copy and update `configs/model-config/course_project/ablation-model-configs/base.yaml` and use the default HW config `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`. DRAM bandwidth scaling uses `configs/model-config/course_project/ablation-model-configs/base.yaml` and `configs/model-config/course_project/ablation-model-configs/base_a100_80GB_1gpu.yaml`

`base.yaml` is essentially identical to the original `configs/model-config/course_project/gemma_3_4b_inf.yaml` except for:
```
Batch size: 16
Window: 1024
local:global interval: 5:1 (6)
Prefill len: 8192
Decode len: 256
```

Base path: `configs/model-config/course_project/ablation-model-configs/`
| File | Batch size scaling | Decode length scaling | DRAM bandwidth scaling |
| --- | --- | --- | --- |
| Log | batch_scale_output.txt | context_scale_output.txt | dram_scale_output.txt |
| Graph | batch_scaling.png | plot_context_scaling.png | plot_dram_scaling.png |

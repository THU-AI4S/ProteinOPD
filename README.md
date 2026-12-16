<div align="center">

<h1>ProteinOPD: Towards Effective and Efficient<br>Preference Alignment for Protein Design</h1>

<p>
  Yulin Zhang<sup>1</sup>,&nbsp;
  He Cao<sup>2</sup>,&nbsp;
  Zihao Jiang<sup>1</sup>,&nbsp;
  Chenyi Zi<sup>3</sup>,&nbsp;
  Zhipeng Zhou<sup>4</sup>,<br>
  Zijing Liu<sup>2</sup>,&nbsp;
  Yu Li<sup>2</sup>,&nbsp;
  Jia Li<sup>3</sup>,&nbsp;
  Ziqi Gao<sup>1</sup>
</p>

<p>
  <sup>1</sup> Tsinghua University &nbsp;&nbsp;
  <sup>2</sup> International Digital Economy Academy<br>
  <sup>3</sup> Hong Kong University of Science and Technology (Guangzhou) &nbsp;&nbsp;
  <sup>4</sup> Nanyang Technological University
</p>

<p>
  <a href="https://arxiv.org/abs/2605.10189"><img src="images/badges/paper-arxiv.svg" alt="Paper: arXiv"></a>
  <a href="https://huggingface.co/purilion/ProteinOPD"><img src="images/badges/model-huggingface.svg" alt="Model: Hugging Face"></a>
  <a href="https://thu-ai4s.github.io/ProteinOPD/"><img src="images/badges/project-page.svg" alt="Project Page"></a>
</p>

</div>

![ProteinOPD framework: teacher model construction, standard OPD, and generalized OPD.](images/pipeline.png)

## Overview

Our framework comprises three stages: teacher model construction, single-objective alignment via standard OPD, and multi-objective alignment via generalized OPD. ProteinOPD flexibly adapts to each scenario, enjoying the effectiveness and efficiency of standard OPD for single-objective alignment and employing our proposed generalized OPD to manage competing objectives in multi-objective settings.

## Getting Started

### Installation

The following setup targets Linux with an NVIDIA GPU and a driver compatible with CUDA 12.6:

```bash
git clone https://github.com/THU-AI4S/ProteinOPD.git
cd ProteinOPD

conda create -n proteinopd python=3.10 -y
conda activate proteinopd
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

### Model Weights

The released unconditional models use ProtGPT2 as their shared backbone. **Each adapter requires the ProtGPT2 base model and tokenizer; an adapter alone is not a complete model.**

| Model | Base model | Weight type | Description | Download |
| --- | --- | --- | --- | --- |
| ProtGPT2 | — | Full model + tokenizer | Shared pretrained backbone | [nferruz/ProtGPT2](https://huggingface.co/nferruz/ProtGPT2) |
| Foldability teacher | ProtGPT2 | Prefix adapter | Foldability-specific teacher | [teachers/fold](https://huggingface.co/purilion/ProteinOPD/tree/main/teachers/fold) |
| Thermostability teacher | ProtGPT2 | Prefix adapter | Thermostability-specific teacher | [teachers/thermo](https://huggingface.co/purilion/ProteinOPD/tree/main/teachers/thermo) |
| Solubility teacher | ProtGPT2 | Prefix adapter | Solubility-specific teacher | [teachers/sol](https://huggingface.co/purilion/ProteinOPD/tree/main/teachers/sol) |
| ProteinOPD | ProtGPT2 | LoRA adapter | Multi-objective aligned student | [opd](https://huggingface.co/purilion/ProteinOPD/tree/main/opd) |

## Examples

### Inference

**1. Download the base model, tokenizer, and ProteinOPD adapter.**

```bash
mkdir -p checkpoints/ProtGPT2 checkpoints/ProteinOPD/opd
for file in config.json merges.txt pytorch_model.bin special_tokens_map.json tokenizer.json vocab.json; do
  curl --fail --location --retry 3 \
    "https://huggingface.co/nferruz/ProtGPT2/resolve/main/$file" \
    --output "checkpoints/ProtGPT2/$file"
done
for file in adapter_config.json adapter_model.safetensors; do
  curl --fail --location --retry 3 \
    "https://huggingface.co/purilion/ProteinOPD/resolve/main/opd/$file" \
    --output "checkpoints/ProteinOPD/opd/$file"
done
```

**2. Generate protein sequences.**

```bash
python unconditional/generate/generate.py \
  --base_model_path checkpoints/ProtGPT2 \
  --adapter_path checkpoints/ProteinOPD/opd \
  --num_sequences 10 \
  --batch_size 1 \
  --max_new_tokens 512 \
  --temperature 0.7 \
  --top_p 0.95 \
  --top_k 500 \
  --repetition_penalty 1.2 \
  --seed 42 \
  --output_json_path outputs/unconditional_generate.json
```

To use another checkpoint, download it from **Model Weights** and replace `--adapter_path` with its local path.

<details>
<summary><strong>Training</strong></summary>

#### 1. Prepare the preference data

Provide your own preference-filtered training and held-out validation data in the following layout:

```text
data/
├── thermo/
│   ├── train.csv
│   └── test.csv
└── sol/
    ├── train.csv
    └── test.csv
```

#### 2. Fine-tune the teachers

Copy the [teacher configuration](unconditional/teacher_construct/prefix_tuning_prot.yaml) for each objective:

```bash
mkdir -p outputs/configs
cp unconditional/teacher_construct/prefix_tuning_prot.yaml outputs/configs/teacher_thermo.yaml
cp unconditional/teacher_construct/prefix_tuning_prot.yaml outputs/configs/teacher_sol.yaml
```

In both configs, set `model_name_or_path` and `tokenizer_name_or_path` to `checkpoints/ProtGPT2`, then update:

| Config | `train_path` | `test_path` | `output_dir` |
| --- | --- | --- | --- |
| `teacher_thermo.yaml` | `data/thermo/train.csv` | `data/thermo/test.csv` | `outputs/teachers/thermo` |
| `teacher_sol.yaml` | `data/sol/train.csv` | `data/sol/test.csv` | `outputs/teachers/sol` |

```bash
WANDB_MODE=disabled python unconditional/teacher_construct/prefix_tuning_prot.py \
  --config outputs/configs/teacher_thermo.yaml
WANDB_MODE=disabled python unconditional/teacher_construct/prefix_tuning_prot.py \
  --config outputs/configs/teacher_sol.yaml
```

#### 3. Run OPD

Set the backbone and at least two teacher checkpoints in [teachers.yaml](unconditional/proteinopd/configs/teachers.yaml). Each `adapter_path` should point to the final `prefix_*` directory containing `adapter_config.json`.

```bash
WANDB_MODE=disabled python unconditional/proteinopd/protein_opd_train.py \
  --student_model_name_or_path checkpoints/ProtGPT2 \
  --teacher_config_path unconditional/proteinopd/configs/teachers.yaml \
  --num_train_samples 16384 \
  --max_new_tokens 512 \
  --top_p 0.95 \
  --top_k 500 \
  --lora_r 64 \
  --lora_alpha 128 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --save_steps 100 \
  --bf16 \
  --report_to none \
  --output_dir outputs/proteinopd
```

For two-GPU training, update the student model path and reporting options in the [DDP launcher](unconditional/proteinopd/scripts/run_protein_opd_ddp.sh), then run:

```bash
WANDB_MODE=disabled bash unconditional/proteinopd/scripts/run_protein_opd_ddp.sh
```

</details>

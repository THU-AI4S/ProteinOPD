# **ProteinOPD: Towards Effective and Efficient Preference Alignment for Protein Design**

Yulin Zhang<sup>1,†</sup>, He Cao<sup>2,†</sup>, Zihao Jiang<sup>1</sup>, Chenyi Zi<sup>3</sup>, Zhipeng Zhou<sup>4</sup>, Zijing Liu<sup>2</sup>, Yu Li<sup>2</sup>, Jia Li<sup>3</sup>, Ziqi Gao<sup>1,*</sup>

<sup>1</sup> Tsinghua University · <sup>2</sup> International Digital Economy Academy<br>
<sup>3</sup> Hong Kong University of Science and Technology (Guangzhou) · <sup>4</sup> Nanyang Technological University

<sup>†</sup> Equal contributions · <sup>*</sup> Corresponding author: [Ziqi Gao](mailto:ziqigao@sz.tsinghua.edu.cn)

**[arXiv](https://arxiv.org/abs/2605.10189) · [Hugging Face Models](https://huggingface.co/purilion/ProteinOPD) · [Project Page](https://thu-ai4s.github.io/ProteinOPD/)**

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

Check the installation:

```bash
python -c "import torch, transformers, datasets, peft, accelerate, yaml; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
```

Run all examples below from the repository root. Unconditional inference also supports CPU execution, which is slower; install the appropriate [PyTorch CPU wheel](https://pytorch.org/get-started/previous-versions/) for your platform in place of the CUDA wheel.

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

The script selects CUDA when available and otherwise uses CPU. Results are saved to `outputs/unconditional_generate.json`; each record contains the generated protein sequence in `response#1`.

To generate with a preference-specific teacher, download its adapter first:

```bash
for objective in fold thermo sol; do
  mkdir -p "checkpoints/ProteinOPD/teachers/$objective"
  for file in adapter_config.json adapter_model.safetensors; do
    curl --fail --location --retry 3 \
      "https://huggingface.co/purilion/ProteinOPD/resolve/main/teachers/$objective/$file" \
      --output "checkpoints/ProteinOPD/teachers/$objective/$file"
  done
done
```

Then reuse the generation command with `--adapter_path checkpoints/ProteinOPD/teachers/thermo`, `checkpoints/ProteinOPD/teachers/sol`, or `checkpoints/ProteinOPD/teachers/fold`. Set a different `--output_json_path` to retain each model's results.

For conditional generation with your own ProLLaMA adapter, use [the conditional inference script](conditional/generate/generate.py) and set the model, adapter, and superfamily in [its configuration](conditional/generate/generate.yaml).

<details>
<summary><strong>Training</strong> — prepare preference-specific teachers, then run OPD</summary>

#### 1. Prepare the preference data

Provide your own preference-filtered training and held-out validation data for thermostability (`thermo`) and solubility (`sol`) in the following layout:

```text
data/
├── thermo/
│   ├── train.csv
│   └── test.csv
└── sol/
    ├── train.csv
    └── test.csv
```

Each CSV must contain a `sequence` column with one amino-acid sequence per row. Additional columns may be retained. Keep your original train/test split; `test.csv` is used for validation and early stopping by the teacher training script. The thermo and sol datasets should contain sequences selected for their respective target properties. These files must be supplied before teacher fine-tuning; inference only needs the released weights.

#### 2. Fine-tune the teachers

First complete the base-model and teacher-adapter downloads in **Inference**. This example fine-tunes the thermo and sol teachers on your data and reuses the released foldability teacher for three-objective OPD.

Create separate training configurations from the existing template:

```bash
python - <<'PY'
import csv
from pathlib import Path
import yaml

root = Path.cwd()
base = root / "checkpoints/ProtGPT2"
template = yaml.safe_load(
    (root / "unconditional/teacher_construct/prefix_tuning_prot.yaml").read_text()
)
config_dir = root / "outputs/configs"
config_dir.mkdir(parents=True, exist_ok=True)

for objective in ("thermo", "sol"):
    splits = {split: root / "data" / objective / f"{split}.csv"
              for split in ("train", "test")}
    for path in splits.values():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if "sequence" not in (reader.fieldnames or []):
                raise ValueError(f"Missing sequence column: {path}")
            if not any(row["sequence"].strip() for row in reader):
                raise ValueError(f"No protein sequences: {path}")
    config = dict(template)
    config.update(
        model_name_or_path=str(base),
        tokenizer_name_or_path=str(base),
        train_path=str(splits["train"]),
        test_path=str(splits["test"]),
        text_column="sequence",
        dataset_name=objective,
        output_dir=str(root / "outputs/teachers" / objective),
        log_dir=str(root / "outputs/logs" / objective),
        run_dir=str(root / "outputs/runs" / objective),
    )
    path = config_dir / f"teacher_{objective}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(path)
PY

WANDB_MODE=disabled python unconditional/teacher_construct/prefix_tuning_prot.py \
  --config outputs/configs/teacher_thermo.yaml
WANDB_MODE=disabled python unconditional/teacher_construct/prefix_tuning_prot.py \
  --config outputs/configs/teacher_sol.yaml
```

The template uses 100 virtual tokens, 50 epochs, and validation-based early stopping. Adjust the generated configs for your hardware and data. Each run saves the final selected prefix adapter in a `prefix_*` subdirectory of its output directory.

#### 3. Configure the teachers and run OPD

Resolve the trained adapter directories and combine them with the released foldability teacher. The weights below follow the existing configuration: foldability `0.3`, thermostability `0.45`, and solubility `0.25`.

```bash
python - <<'PY'
from pathlib import Path
import yaml

root = Path.cwd()

def trained_adapter(objective):
    output = root / "outputs/teachers" / objective
    candidates = [path.parent for path in output.glob("prefix_*/adapter_config.json")
                  if not path.parent.name.endswith("_best_tmp")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one final adapter under {output}, found {candidates}")
    return candidates[0]

paths = {
    "fold": root / "checkpoints/ProteinOPD/teachers/fold",
    "thermo": trained_adapter("thermo"),
    "sol": trained_adapter("sol"),
}
teachers = []
for name, weight in (("fold", 0.3), ("thermo", 0.45), ("sol", 0.25)):
    adapter = paths[name]
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / filename).is_file():
            raise FileNotFoundError(adapter / filename)
    teachers.append(dict(name=name, adapter_path=str(adapter), weight=weight, temperature=0.7))

config = dict(
    log_teacher_entropy=False,
    teacher_backbone_path=str(root / "checkpoints/ProtGPT2"),
    teachers=teachers,
)
path = root / "outputs/configs/teachers.yaml"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(yaml.safe_dump(config, sort_keys=False))
print(path)
PY
```

Run generalized OPD on a single GPU with BF16 support:

```bash
WANDB_MODE=disabled python unconditional/proteinopd/protein_opd_train.py \
  --student_model_name_or_path checkpoints/ProtGPT2 \
  --teacher_config_path outputs/configs/teachers.yaml \
  --num_train_samples 16384 \
  --prompt_mode unconditional \
  --max_new_tokens 512 \
  --temperature 1.0 \
  --repetition_penalty 1.2 \
  --top_p 0.95 \
  --top_k 500 \
  --beta 0.5 \
  --top_k_loss 0 \
  --useloss jsd \
  --student_tune_mode lora \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --lora_target_modules c_attn c_proj c_fc \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-5 \
  --num_train_epochs 1.0 \
  --warmup_ratio 0.1 \
  --logging_steps 1 \
  --save_steps 100 \
  --sample \
  --sample_steps 100 \
  --sample_num_sequences 10 \
  --sample_temperature 0.7 \
  --sample_batch_size 1 \
  --bf16 \
  --report_to none \
  --output_dir outputs/proteinopd
```

On GPUs without BF16 support, replace `--bf16` with `--fp16`. OPD samples trajectories from the student online; it does not read the teacher-training CSVs. The resulting LoRA adapter is saved to `outputs/proteinopd`, and can be used with the **Inference** command by setting `--adapter_path outputs/proteinopd`.

For two-GPU training, use [the existing DDP launcher](unconditional/proteinopd/scripts/run_protein_opd_ddp.sh). Set `--student_model_name_or_path` to your downloaded ProtGPT2 directory, `--teacher_config_path` to the generated `outputs/configs/teachers.yaml`, and `--report_to none` before running:

```bash
WANDB_MODE=disabled bash unconditional/proteinopd/scripts/run_protein_opd_ddp.sh
```

The launcher uses two processes and BF16 through [the Accelerate configuration](unconditional/proteinopd/accelerate_ddp.yaml); adjust precision and batch size for your GPUs.

For the conditional track, the existing entry points are:

- [ProLLaMA teacher fine-tuning](conditional/teacher_construct/scripts/run_it_lora_multigpu.sh): set the local backbone, train/validation instruction files (`instruction`, `input`, `output`), output directory, and GPU IDs.
- [Conditional OPD configuration](conditional/proteinopd/configs/prollama_protein_opd_example.yaml) and [launcher](conditional/proteinopd/scripts/run_prollama_protein_opd_ddp.sh): set the local student/teacher paths and GPU IDs.
- [Conditional inference](conditional/generate/generate.py) and [configuration](conditional/generate/generate.yaml): set the model, adapter, and target superfamily.

</details>

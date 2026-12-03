# ProteinOPD

Paper: [ProteinOPD: Towards Effective and Efficient Preference Alignment for Protein Design](https://arxiv.org/abs/2605.10189)

Project page: [https://thu-ai4s.github.io/ProteinOPD/](https://thu-ai4s.github.io/ProteinOPD/)

ProteinOPD currently contains two training and generation tracks:

- `unconditional`: ProtGPT2 prefix-tuning teacher construction, ProtGPT2 geometric ProteinOPD training, and unconditional generation.
- `conditional`: ProLLaMA LoRA instruction-tuning teacher construction, ProLLaMA geometric ProteinOPD training, and conditional generation.

## Pipeline

![ProteinOPD pipeline](images/pipeline.png)

## Colab Notebooks
- [Inference](notebooks/proteinopd_inference.ipynb): the recommended Colab entry point for generating protein sequences from the released unconditional and conditional multi-preference aligned adapters.
[![Open Inference in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/THU-AI4S/ProteinOPD/blob/main/notebooks/proteinopd_inference.ipynb)

## Environment Setup

Create the conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate proteinopd
```

`environment.yml` uses `pytorch-cuda=12.1` by default. If your server driver or cluster image requires another CUDA version, edit the `pytorch-cuda` version in `environment.yml` before creating the environment.

Check the core dependencies after installation:

```bash
python -c "import torch, transformers, datasets, peft, accelerate, yaml; print('torch', torch.__version__)"
```

## Unconditional Model Weights

The released unconditional teacher weights and ProteinOPD-trained model weights are hosted in the [purilion/ProteinOPD](https://huggingface.co/purilion/ProteinOPD/tree/main) Hugging Face repository:

- [Unconditional teacher weights](https://huggingface.co/purilion/ProteinOPD/tree/main)
- [Unconditional ProteinOPD model weights](https://huggingface.co/purilion/ProteinOPD/tree/main/opd)

## ProtGPT2 Prefix Teacher Construction

Edit the configuration file:

```text
unconditional/teacher_construct/prefix_tuning_prot.yaml
```

Run:

```bash
python unconditional/teacher_construct/prefix_tuning_prot.py \
  --config unconditional/teacher_construct/prefix_tuning_prot.yaml
```

Set `train_path` and `test_path` to your own CSV files containing the sequence column specified by `text_column`; the default is `sequence`. The output is a PEFT prefix adapter.

## ProLLaMA LoRA Teacher Construction

Edit the model, data, and output paths in:

```text
conditional/teacher_construct/scripts/run_it_lora_multigpu.sh
```

Run:

```bash
bash conditional/teacher_construct/scripts/run_it_lora_multigpu.sh
```

Set `TRAIN_FILE` and `VALIDATION_FILE` to your own instruction JSON/JSONL files with `instruction`, `input`, and `output` fields. The output is a ProLLaMA LoRA adapter.

## ProtGPT2 Generalized ProteinOPD

Edit the teacher configuration:

```text
unconditional/proteinopd/configs/teachers.yaml
```

Run:

```bash
bash unconditional/proteinopd/scripts/run_protein_opd_ddp.sh
```

## ProLLaMA Generalized ProteinOPD

Edit the configuration file:

```text
conditional/proteinopd/configs/prollama_protein_opd_example.yaml
```

Run:

```bash
bash conditional/proteinopd/scripts/run_prollama_protein_opd_ddp.sh
```

### Periodic OPD sampling

Both OPD trainers can independently sample the current student after an optimizer step. Unconditional training uses the CLI options `--sample`, `--sample_steps`, `--sample_num_sequences`, `--sample_temperature`, and `--sample_batch_size`. Conditional training uses the matching keys under `generation` in its YAML config. Samples are written to `<output_dir>/samples/samples_step_<step>.json` and are also logged as W&B tables when W&B reporting is enabled. This is separate from `save_generations`, which records the on-policy rollouts used by the training loss.

## Generation

ProtGPT2 unconditional generation:

```bash
python unconditional/generate/generate.py \
  --config unconditional/generate/generate.yaml
```

ProLLaMA conditional generation:

```bash
python conditional/generate/generate.py \
  --config conditional/generate/generate.yaml
```

Both `generate.py` scripts read `generate.yaml` from the same directory by default.

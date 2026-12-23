# Multilingual Knowledge Distillation

A large model (Qwen2.5-7B) teaches two small ones (Qwen2.5-1.5B and Llama-3.2-1B) to reason step by step in English, Hindi, Bengali, Kannada and Tamil.

**Status:** the full training has not been run yet, so there are no results.

| File | Job |
|---|---|
| `dataset_generation.py` | Picks up to 10,000 questions and saves the teacher's answers |
| `train_distill.py` | Keeps the good answers and trains a student on them |
| `inference_eval.py` | Runs a student and reports accuracy per language |
| `utils.py` | Prompt, answer parsing, language check, vLLM |
| `run_distillation.sh` | Runs everything |
| `test_pipeline.py` | Quick checks without a GPU |

## Run

Needs Linux, an NVIDIA GPU, Python 3.10 and the course's `data/dataset.jsonl`. Llama also needs its licence accepted on Hugging Face.

```bash
pip install -r requirements.txt
BASELINES=1 bash run_distillation.sh
```

The 7B teacher does not fit on a 16 GB GPU at float16. Use a 32 GB GPU, or a quantized teacher (`Qwen/Qwen2.5-7B-Instruct-AWQ`).

`train.jsonl` has one field beyond the assignment's format, `options`, because the student needs to see the choices.

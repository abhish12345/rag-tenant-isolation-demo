# Fine-tuning Phi-2 for IT support

This optional experiment compares the base [Phi-2 model](https://huggingface.co/microsoft/phi-2) with a QLoRA adapter on synthetic support tickets. The service runs independently. No checkpoint, benchmark results or validated hardware minimum are provided.

## Run the experiment

Use a separate Python 3.11 environment with a CUDA-compatible PyTorch installation and GPU supported by bitsandbytes. Review the model terms and allow space for weights and checkpoints. Run from the repository root.

```bash
python -m pip install -e ".[finetune]"
python finetune/train.py
python finetune/evaluate.py
```

Training uses dataset_train.jsonl and writes to finetune/checkpoints/phi2-qlora/. Keep dataset_eval.jsonl separate. Each JSON line has instruction, input and output fields. The model predicts a category and suggested resolution.

## Configuration and interpretation

The script uses 4-bit NF4 weights, rank 16, alpha 32, two epochs, a batch size of four and four gradient accumulation steps. Review train.py before adjusting memory use.

Evaluation reports mean ROUGE-L F1 and keyword overlap accuracy on the held-out set. Neither measures whether a proposed resolution is safe. If the adapter is missing, only the base model is evaluated. Record model revision, hardware, package versions and dataset changes alongside any results.

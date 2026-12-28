# Training the device-type adapter (M3)

LoRA fine-tuning of `mlx-community/Meta-Llama-3-8B-Instruct-4bit` with MLX-LM on the laptop
(MacBook Pro, M4, 16 GB).

| Setting | Value |
|---|---|
| Base model | LLaMA 3 8B Instruct, 4-bit (groups of 64), frozen |
| Adapter | LoRA rank 8, scale 16, dropout 0.05, on `q_proj` and `v_proj` of the last 8 of 32 layers |
| Trainable parameters | 851,968 (0.011% of the model) |
| Optimisation | learning rate 1e-4, batch size 1, 1,000 iterations (0.107 epoch), seed 42, max length 768, prompt masked |
| Data | `data/train.jsonl` 9,367 · `data/valid.jsonl` 520 · `data/test.jsonl` 521 (split once, before training) |
| Result | test loss 0.307 on all 521 test examples (perplexity 1.359) |

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "mlx-lm[train]"
cd training
mlx_lm.lora --config config.yaml          # trains and writes adapters/
mlx_lm.lora --config eval_config.yaml     # test loss on all 521 test examples
```

Quick generation check (the system instruction from the training data must be given, as in
`test_prompt.txt`):

```bash
mlx_lm.generate --model mlx-community/Meta-Llama-3-8B-Instruct-4bit --adapter-path adapters \
  --prompt "Turn on the bedroom lights."
```

The device-relevance evaluation (DRS on the 521 test commands) is in
`homellama_core/homellama/evaluation/`; see `homellama_core/EVALUATION.md`.

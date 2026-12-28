# Trained adapter

Put the final adapter from the 1,000-iteration run here:

* `adapters.safetensors`
* `adapter_config.json`

These are the files that `mlx_lm.lora --config ../config.yaml` writes to `adapters/`. The planner
loads them with the base model `mlx-community/Meta-Llama-3-8B-Instruct-4bit`. The base model is
downloaded from Hugging Face on first use and is not stored in this repository.

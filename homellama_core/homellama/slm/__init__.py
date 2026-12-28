"""Module 3: Fine-Tuned Local SLM (LLaMA 3 8B + LoRA adapter) and the planner around it."""
from .model import LocalModel, Stage, common_length, describe_split, resolve_adapter
from .parsing import parse_actions, parse_set, same_actions, same_types
from .planner import WARMUP_COMMAND, Planner, enforce_kind
from .prompts import (FEW_SHOT, INSTRUCTION, PREFERENCE, QUESTION, RETRY_NOTE, STEP3_SYSTEM, command_kind,
                      load_step1_system_prompt, numeric_state, prompt_fingerprint, step3_fixed_messages,
                      step3_user_message)

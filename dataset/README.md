# Training dataset (M2)

`HomeLLaMA_Training_Dataset_Final.jsonl`: 10,408 command–device examples over 74 device types,
one fixed system prompt. Each line holds `messages` (system, user) and the target `response`
(the set of relevant device types).

How it was made (term paper, Section IV-B and Fig. 2):

1. Start: the HomeLLaMA authors' public release, 9,622 records over 52 device types (made with
   GPT-4-Turbo according to the paper).
2. GLM-5.3: cleaned labels and mapped device names to 74 types (9,620 records); generated 681 new
   commands.
3. ChatGPT: merged both sets and converted the format (10,301 records).
4. GLM-5.3: targeted clean-up of format errors, garbled commands, over-labelled answers and
   near-duplicates, plus 170 coverage examples (10,411 records).
5. ChatGPT: final label corrections, 284 changed and 3 duplicates removed (10,408 records).

The training split in `../training/data/` was made once from this file, before training.
Labels are AI-assisted and not human-verified, and 91.7% of the commands occur verbatim in the
authors' release.

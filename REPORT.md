# Multilingual Knowledge Distillation: report draft

## Strategy

The teacher (Qwen2.5-7B) solves each question step by step in the question's language. The students (Qwen2.5-1.5B and Llama-3.2-1B) are then trained to write the same text. Three choices matter most:

1. **Same-language reasoning.** The prompt asks for reasoning in the question's language and ends with a reminder in that language.
2. **Only good answers are used.** An answer is dropped if it is wrong or if fewer than half its letters are in the right script. Wrong reasoning would teach the student mistakes.
3. **Languages are rebalanced.** The filter may remove more low-resource answers. Each example's loss is therefore multiplied by 1/sqrt(number of examples in its language), scaled to average 1.

Training uses LoRA, and the loss covers only the reasoning and answer, not the question.

## In-family and cross-family students

Qwen and Llama split text into different tokens, so the teacher's token probabilities cannot be compared directly with Llama's. We distil through text instead: each student re-tokenizes the teacher's answer with its own tokenizer and chat format. The same code then works for both. The cost is that the student sees only the teacher's chosen words, not its full probabilities.

## Results

Not run yet. Fill this in from the `metrics_*.txt` files.

| Model | English | Hindi | Bengali | Kannada | Tamil |
|---|---|---|---|---|---|
| Teacher, Qwen2.5-7B | | | | | |
| Qwen2.5-1.5B, base | | | | | |
| Qwen2.5-1.5B, distilled | | | | | |
| Llama-3.2-1B, base | | | | | |
| Llama-3.2-1B, distilled | | | | | |

## English and non-English

To be written once there are results.

## Help received

The code and this draft were written with Claude (an LLM).

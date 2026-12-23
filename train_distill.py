"""Part B: teach a student to write the teacher's reasoning (LoRA fine-tuning).

1. Keep only teacher answers that are correct and in the question's language.
2. Give languages with fewer good answers a larger weight in the loss.
3. Train the student on the teacher's text, so different tokenizers do not matter.
"""
import argparse
import math
import random
import time
from collections import Counter

import torch
import torch.nn.functional as F

from utils import LANGUAGES, NAMES, chat_ids, in_right_language, make_prompt, read_jsonl


def keep_good(rows):
    return [r for r in rows
            if r["final_answer"] and r["final_answer"] == r["gold_answer"]
            and in_right_language(r["teacher_generation"], r["language"])]


def language_weights(rows):
    """Weight = 1 / sqrt(count), scaled so that the average over examples is 1."""
    counts = Counter(r["language"] for r in rows)
    raw = {lang: 1 / math.sqrt(n) for lang, n in counts.items()}
    mean = sum(raw[lang] * n for lang, n in counts.items()) / len(rows)
    return {lang: w / mean for lang, w in raw.items()}


def encode(row, tokenizer, max_len):
    """Prompt tokens get label -100, so only the reasoning and answer are learnt."""
    prompt = chat_ids(tokenizer, make_prompt(row))
    reply = tokenizer(row["teacher_generation"], add_special_tokens=False)["input_ids"]
    reply = reply + [tokenizer.eos_token_id]
    if len(prompt) + len(reply) > max_len:
        return None  # cutting it would remove the final answer
    return {"ids": prompt + reply, "labels": [-100] * len(prompt) + reply,
            "language": row["language"]}


def make_batch(examples, weights, pad_id, device):
    size = max(len(e["ids"]) for e in examples)
    pad = lambda x, value: x + [value] * (size - len(x))
    return (
        torch.tensor([pad(e["ids"], pad_id) for e in examples], device=device),
        torch.tensor([pad([1] * len(e["ids"]), 0) for e in examples], device=device),
        torch.tensor([pad(e["labels"], -100) for e in examples], device=device),
        torch.tensor([weights[e["language"]] for e in examples], device=device),
    )


def distill_loss(logits, labels, weights):
    """Average loss per example, multiplied by its language weight."""
    logits, labels = logits[:, :-1], labels[:, 1:]  # each token predicts the next
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                           labels.reshape(-1), ignore_index=-100, reduction="none")
    loss = loss.view(labels.shape).sum(1) / (labels != -100).sum(1)
    return (loss * weights).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_model", default="Qwen/Qwen2.5-7B-Instruct",
                   help="not loaded: the teacher's answers are already in --train_data")
    p.add_argument("--student_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--train_data", default="train.jsonl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--time_limit", type=float, default=210, help="minutes")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    start = time.time()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"

    # Data
    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    rows = read_jsonl(args.train_data)
    good = keep_good(rows)
    data = [e for e in (encode(r, tokenizer, args.max_len) for r in good) if e]
    if not data:
        raise SystemExit("No usable training examples")
    weights = language_weights(data)
    print(f"{len(rows)} teacher answers, {len(good)} good, {len(data)} short enough")
    for lang in LANGUAGES:
        if lang in weights:
            n = sum(e["language"] == lang for e in data)
            print(f"  {NAMES[lang]}: {n} examples, weight {weights[lang]:.2f}")

    # Model: only the small LoRA layers are trained
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model, torch_dtype=torch.float16 if cuda else torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])).to(device)
    model.print_trainable_parameters()

    params = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(data) / args.batch_size)
    total = args.epochs * math.ceil(batches_per_epoch / args.grad_accum)
    warmup = max(1, total // 20)
    # Rise to the full learning rate, then fall slowly to zero.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pad_id = tokenizer.eos_token_id  # padding is masked out, so any token works

    # Training loop
    model.train()
    step, running, out_of_time = 0, [], False
    for epoch in range(args.epochs):
        random.shuffle(data)
        for b in range(batches_per_epoch):
            batch = data[b * args.batch_size:(b + 1) * args.batch_size]
            ids, mask, labels, w = make_batch(batch, weights, pad_id, device)
            with torch.autocast(device, dtype=torch.float16, enabled=cuda):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = distill_loss(logits, labels, w)
            scaler.scale(loss / args.grad_accum).backward()
            running.append(loss.item())

            if (b + 1) % args.grad_accum == 0 or b + 1 == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                step += 1
                if step % 10 == 0 or step == total:
                    print(f"epoch {epoch + 1} step {step}/{total} "
                          f"loss {sum(running) / len(running):.4f}", flush=True)
                    running = []
                if time.time() - start > args.time_limit * 60:
                    out_of_time = True
                    break
        if out_of_time:
            print("Stopping early because of the time limit")
            break

    # Merge LoRA into the student, so it can be loaded like a normal model
    model = model.merge_and_unload()
    model.config.use_cache = True
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved the student to {args.output_dir}")


if __name__ == "__main__":
    main()

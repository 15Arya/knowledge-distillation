"""Part A: sample questions and ask the teacher to solve them."""
import argparse
import random
import time

from utils import (LANGUAGES, NAMES, Generator, in_right_language, lang_code,
                   make_prompt, parse_answer, read_jsonl, write_jsonl)

MAX_TRAIN = 10_000


def split_data(rows, counts, val_per_lang, seed):
    """Pick `counts` training and `val_per_lang` validation questions per language."""
    rng = random.Random(seed)
    groups = {lang: [] for lang in LANGUAGES}
    seen = set()
    for row in rows:
        key = row["question"].strip()
        if key not in seen:  # drop repeats so none can be in both sets
            seen.add(key)
            groups[lang_code(row["language"])].append(row)

    train, val = [], []
    for lang, count in zip(LANGUAGES, counts):
        group = groups[lang]
        if count + val_per_lang > len(group):
            raise ValueError(f"{NAMES[lang]}: asked for {count} + {val_per_lang}, "
                             f"but there are only {len(group)} questions")
        rng.shuffle(group)
        val += group[:val_per_lang]
        train += group[val_per_lang:val_per_lang + count]
    # Mix the languages, so stopping early still leaves all of them covered.
    rng.shuffle(train)
    return train, val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--num_samples", default="2800,2200,2000,1600,1400",
                   help="counts for English,Hindi,Bengali,Kannada,Tamil")
    p.add_argument("--output_file", default="train.jsonl")
    p.add_argument("--input_file", default="data/dataset.jsonl")
    p.add_argument("--val_file", default="val.jsonl")
    p.add_argument("--val_per_lang", type=int, default=100)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--quantization", default=None, help="e.g. awq, for a 16 GB GPU")
    p.add_argument("--chunk_size", type=int, default=500)
    p.add_argument("--time_limit", type=float, default=210, help="minutes")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    start = time.time()

    counts = [int(x) for x in args.num_samples.split(",")]
    if len(counts) != 5 or min(counts) < 0 or sum(counts) > MAX_TRAIN:
        p.error("--num_samples needs 5 counts that add up to at most 10000")
    if args.max_tokens > 2048:
        p.error("--max_tokens can be at most 2048")

    train, val = split_data(read_jsonl(args.input_file), counts, args.val_per_lang, args.seed)
    write_jsonl(args.val_file, val)

    teacher = Generator(args.teacher_model, quantization=args.quantization)
    done = []
    for i in range(0, len(train), args.chunk_size):
        chunk_start = time.time()
        chunk = train[i:i + args.chunk_size]
        outputs = teacher.generate([make_prompt(r) for r in chunk], args.max_tokens)
        for row, text in zip(chunk, outputs):
            done.append({
                "question": row["question"],
                "options": row["options"],
                "final_answer": parse_answer(text),
                "gold_answer": row["answer"],
                "language": lang_code(row["language"]),
                "subject": row.get("subject", ""),
                "teacher_generation": text,
            })
        write_jsonl(args.output_file, done)  # save progress after every chunk
        print(f"{len(done)}/{len(train)} questions done", flush=True)
        # Stop if another chunk of the same length would pass the limit.
        now = time.time()
        if (now - start) + (now - chunk_start) > args.time_limit * 60:
            print("Stopping early because of the time limit")
            break

    for lang in LANGUAGES:
        rows = [r for r in done if r["language"] == lang]
        if rows:
            right = sum(r["final_answer"] == r["gold_answer"] for r in rows)
            native = sum(in_right_language(r["teacher_generation"], lang) for r in rows)
            print(f"{NAMES[lang]}: {len(rows)} questions, "
                  f"{100 * right / len(rows):.1f}% correct, "
                  f"{100 * native / len(rows):.1f}% in the right language")


if __name__ == "__main__":
    main()

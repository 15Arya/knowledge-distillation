"""Part C: run a student and report its accuracy for each language."""
import argparse

from utils import (LANGUAGES, NAMES, Generator, lang_code, make_prompt,
                   parse_answer, read_jsonl, write_jsonl)


def report(predictions):
    lines = []
    for lang in LANGUAGES:
        rows = [r for r in predictions if r["language"] == lang]
        if rows:
            right = sum(r["predicted_answer"] == r["gold_answer"] for r in rows)
            lines.append(f"{NAMES[lang].upper()} ACCURACY: {100 * right / len(rows):.2f}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", required=True)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--test_data", default=None)
    p.add_argument("--output_predictions", default="predictions.jsonl")
    p.add_argument("--report_file", default="metrics.txt")
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--quantization", default=None)
    p.add_argument("--prompt", default=None, help="answer one raw prompt and exit")
    args = p.parse_args()
    if not args.prompt and not args.test_data:
        p.error("give either --test_data or --prompt")

    model = Generator(args.base_model, args.adapter_path, quantization=args.quantization)
    if args.prompt:
        print(model.generate([args.prompt], args.max_tokens)[0])
        return

    rows = read_jsonl(args.test_data)
    outputs = model.generate([make_prompt(r) for r in rows], args.max_tokens)
    predictions = [{
        "language": lang_code(row["language"]),
        "subject": row.get("subject", ""),
        "question": row["question"],
        "gold_answer": row["answer"],
        "predicted_answer": parse_answer(text),
        "generation": text,
    } for row, text in zip(rows, outputs)]

    write_jsonl(args.output_predictions, predictions)
    text = report(predictions)
    with open(args.report_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()

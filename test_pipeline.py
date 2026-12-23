"""Quick checks that need no GPU. vLLM and the tokenizer are replaced by fakes."""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

import dataset_generation
import inference_eval
import train_distill
import utils

WORDS = {"en": "because this is true", "hi": "क्योंकि यह सही है", "bn": "কারণ এটি সঠিক",
         "kn": "ಏಕೆಂದರೆ ಇದು ಸರಿ", "ta": "ஏனெனில் இது சரி"}


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "<user>" + messages[0]["content"] + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class FakeLLM:
    """Always reasons in the question's language and answers B."""

    def __init__(self, **kwargs):
        pass

    def generate(self, prompts, params, lora_request=None):
        results = []
        for p in prompts:
            text = "".join(map(chr, p["prompt_token_ids"]))
            lang = next(k for k, v in utils.REMINDERS.items() if v in text)
            out = types.SimpleNamespace(text=WORDS[lang] + "\n#### ANSWER: (B)")
            results.append(types.SimpleNamespace(outputs=[out]))
        return results


def fake_modules():
    auto = types.SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())
    return mock.patch.dict(sys.modules, {
        "vllm": types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **k: k),
        "transformers": types.SimpleNamespace(AutoTokenizer=auto)})


def fake_data(n):
    return [{"question": f"{lang} question {i}", "options": ["x", "y"], "answer": "AB"[i % 2],
             "subject": "s", "language": lang, "source": "t"}
            for lang in utils.LANGUAGES for i in range(n)]


class Tests(unittest.TestCase):
    def test_parse_answer(self):
        for text, want in [("#### ANSWER: (J) 1 and $100", "J"), ("#### ANSWER: C", "C"),
                           ("#### ANSWER: **(D)**", "D"), ("no answer", ""),
                           ("#### ANSWER: (A)\n#### ANSWER: (B)", "B"),
                           ("#### ANSWER: Because", "")]:
            self.assertEqual(utils.parse_answer(text), want)

    def test_language_check(self):
        for lang, words in WORDS.items():
            self.assertTrue(utils.in_right_language(words, lang))
            if lang != "en":
                self.assertFalse(utils.in_right_language(WORDS["en"], lang))
                self.assertFalse(utils.in_right_language(words, "en"))

    def test_loss_ignores_prompt_and_uses_weights(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 4, 7)
        labels = torch.tensor([[-100, -100, 3, 5], [-100, 2, 6, -100]])
        logp = logits.log_softmax(-1)
        first = -(logp[0, 1, 3] + logp[0, 2, 5]) / 2
        second = -(logp[1, 0, 2] + logp[1, 1, 6]) / 2
        got = train_distill.distill_loss(logits, labels, torch.tensor([1.0, 3.0]))
        self.assertAlmostEqual(got.item(), ((first + 3 * second) / 2).item(), places=5)

    def test_language_weights(self):
        rows = [{"language": "en"}] * 400 + [{"language": "ta"}] * 100
        w = train_distill.language_weights(rows)
        self.assertAlmostEqual(w["ta"] / w["en"], 2)
        self.assertAlmostEqual((400 * w["en"] + 100 * w["ta"]) / 500, 1)

    def test_generation_filtering_and_evaluation(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d, fake_modules():
            os.chdir(d)
            try:
                utils.write_jsonl("all.jsonl", fake_data(20))
                with mock.patch.object(sys, "argv", [
                        "x", "--input_file", "all.jsonl", "--num_samples", "10,10,10,10,10",
                        "--val_per_lang", "4", "--chunk_size", "7"]):
                    dataset_generation.main()
                train, val = utils.read_jsonl("train.jsonl"), utils.read_jsonl("val.jsonl")
                self.assertEqual((len(train), len(val)), (50, 20))
                self.assertFalse({r["question"] for r in train} & {r["question"] for r in val})

                good = train_distill.keep_good(train)
                self.assertEqual(len(good), sum(r["gold_answer"] == "B" for r in train))
                e = train_distill.encode(good[0], FakeTokenizer(), 5000)
                learnt = "".join(chr(x) for x in e["labels"] if x > 0)
                self.assertEqual(learnt, good[0]["teacher_generation"])
                self.assertIsNone(train_distill.encode(good[0], FakeTokenizer(), 50))

                with mock.patch.object(sys, "argv", [
                        "x", "--base_model", "m", "--test_data", "val.jsonl"]):
                    inference_eval.main()
                want = 100 * sum(r["answer"] == "B" for r in val if r["language"] == "ta") / 4
                self.assertIn(f"TAMIL ACCURACY: {want:.2f}", open("metrics.txt").read())
                self.assertEqual(len(utils.read_jsonl("predictions.jsonl")), 20)
            finally:
                os.chdir(old)

    def test_too_many_samples_is_refused(self):
        with mock.patch.object(sys, "argv", ["x", "--num_samples", "9000,2000,0,0,0"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            dataset_generation.main()


if __name__ == "__main__":
    unittest.main()

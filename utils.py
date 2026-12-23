"""Helpers shared by all three scripts."""
import json
import re

LANGUAGES = ["en", "hi", "bn", "kn", "ta"]
NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "kn": "Kannada", "ta": "Tamil"}

# Unicode range of each script, used to check the language of a reasoning trace.
SCRIPTS = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF),
           "kn": (0x0C80, 0x0CFF), "ta": (0x0B80, 0x0BFF)}

# A short reminder in the language itself, to stop the model drifting to English.
REMINDERS = {
    "en": "Please think step by step in English.",
    "hi": "कृपया चरण-दर-चरण हिंदी में सोचें।",
    "bn": "অনুগ্রহ করে ধাপে ধাপে বাংলায় চিন্তা করুন।",
    "kn": "ದಯವಿಟ್ಟು ಹಂತ ಹಂತವಾಗಿ ಕನ್ನಡದಲ್ಲಿ ಯೋಚಿಸಿ.",
    "ta": "தயவுசெய்து படிப்படியாக தமிழில் சிந்தியுங்கள்.",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def lang_code(value):
    """Accept both 'hi' and 'Hindi'."""
    value = value.strip().lower()
    for code, name in NAMES.items():
        if value in (code, name.lower()):
            return code
    raise ValueError(f"Unknown language: {value}")


def make_prompt(row):
    """The same prompt is used for the teacher and the students."""
    lang = lang_code(row["language"])
    options = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(row["options"]))
    return (
        "Solve this multiple-choice question. "
        f"First explain your reasoning step by step in {NAMES[lang]}. "
        "Then finish with one line in exactly this format:\n"
        "#### ANSWER: (letter)\n\n"
        f"Question: {row['question']}\n\nOptions:\n{options}\n\n{REMINDERS[lang]}"
    )


def parse_answer(text):
    """Return the letter from the last '#### ANSWER: (X)', or '' if there is none."""
    found = re.findall(r"ANSWER\s*:\s*\**\s*\(?([A-Z])\b", text)
    return found[-1] if found else ""


def in_right_language(text, lang):
    """True if at least half of the letters are in the script of the language."""
    latin = sum(c.isascii() and c.isalpha() for c in text)
    if lang == "en":
        other = sum(any(a <= ord(c) <= b for a, b in SCRIPTS.values()) for c in text)
        return latin > other
    low, high = SCRIPTS[lang]
    native = sum(low <= ord(c) <= high for c in text)
    return native > 0 and native >= latin


def chat_ids(tokenizer, prompt):
    """Turn a prompt into token ids using the model's own chat format."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        # Llama's template inserts today's date. Fix it so that training and
        # testing always see the same prompt.
        date_string="26 Jul 2024",
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


class Generator:
    """Generates text with vLLM."""

    def __init__(self, model, adapter=None, max_model_len=4096, quantization=None):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.max_model_len = max_model_len
        self.lora = None
        if adapter:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("student", 1, adapter)
        # V100 GPUs do not support bfloat16, so use float16.
        self.llm = LLM(model=model, dtype="float16", max_model_len=max_model_len,
                       quantization=quantization, enable_lora=bool(adapter),
                       max_lora_rank=64, gpu_memory_utilization=0.9)

    def generate(self, prompts, max_tokens=2048):
        from vllm import SamplingParams

        ids = [chat_ids(self.tokenizer, p) for p in prompts]
        # A prompt that leaves no room for an answer gets an empty output.
        ok = [i for i, x in enumerate(ids) if len(x) <= self.max_model_len - 256]
        outputs = [""] * len(prompts)
        if ok:
            results = self.llm.generate(
                [{"prompt_token_ids": ids[i]} for i in ok],
                SamplingParams(temperature=0, max_tokens=max_tokens),
                lora_request=self.lora,
            )
            for i, r in zip(ok, results):
                outputs[i] = r.outputs[0].text.strip()
        return outputs

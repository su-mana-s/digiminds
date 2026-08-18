
from __future__ import annotations
from tqdm.auto import tqdm
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from wandb import login

MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEMPERATURE = 0.9
TOP_P = 0.9
MAX_NEW_TOKENS = 400
BATCH_SIZE = 16               # raise if VRAM allows; lower to 8 on OOM
PER_GPU_MEM = "13GiB"         # cap per card so layers spread across both T4s

# try:
#     from kaggle_secrets import UserSecretsClient
#     from huggingface_hub import login
#     secrets = UserSecretsClient()
#     token = secrets.get_secret("digiminds")
#     print("Token loaded:", bool(token))
#     login(token=token)
# except Exception:
#     print("WARNING: no HF_TOKEN (Kaggle Secret or env); gated")

GENERATION_SYSTEM = (
    "You are writing short literary fiction for an interpretability research "
    "corpus. Write vivid, concrete, character-driven scenes. Return only the "
    "story, with no preamble or commentary."
)

# --- Axes -------------------------------------------------------------------
EMOTIONS: dict[str, str] = {
    "distress": ("acute anxiety and alarm; a situation that feels overwhelming "
                 "and out of control; a racing, unsafe, spiralling inner state"),
    "sadness": ("grief and sorrow; a heavy, downhearted low mood; mournful loss "
                "and quiet weight in the chest"),
    "joy": ("elation and delight; warm, buoyant happiness; a celebratory lift "
            "of the spirits"),
    "calm": "serene composure; relaxed, unhurried ease; settled, tranquil peace"
    # stretch:
    # "fear": "acute fright and dread of an imminent threat; fight-or-flight alarm",
    # "frustration": ("thwarted effort and mounting exasperation; blocked goals; "
    #                 "irritation building with each new obstacle"
                    # ),
}
NEUTRAL_DESCRIPTION = ("a plain, emotionally flat, matter-of-fact account of the "
                       "scene; no strong feeling in either direction; procedural, "
                       "observational prose")
PLACEBO: dict[str, str] = {
    "formal": "a formal, technical, bureaucratic register with precise diction",
    "casual": "a loose, chatty, colloquial register with everyday diction",
}
AXES: dict[str, dict[str, str]] = {
    "emotion": {**EMOTIONS, "neutral": NEUTRAL_DESCRIPTION},
    "placebo": PLACEBO,
}

DEFAULT_TOPICS = [
    "a chef in a small restaurant", "a long-distance runner",
    "a programmer debugging late at night", "a parent with a sick toddler",
    "an artist finishing a painting", "a hiker on a difficult trail",
    "a graduate student writing a dissertation",
    "a musician practicing a difficult piece",
    "a surgeon during a complicated operation",
    "a teacher in a chaotic classroom", "an entrepreneur pitching investors",
    "an emergency-room nurse during a busy shift",
    "a translator working on a poem", "a blacksmith making a knife",
    "a journalist on a tight deadline", "a gardener tending a difficult plot",
    "a software engineer in a code review", "a midwife during a difficult birth",
    "a researcher running an experiment", "a fisherman before dawn",
    "a chess player in a tournament", "a video editor finalizing a documentary",
    "a librarian organizing a special collection",
    "a barista during the morning rush", "a sound engineer mixing an album",
    "a baker pulling bread from the oven", "an accountant during tax season",
    "a stage actor before an opening", "a carpenter framing a house",
    "a lawyer preparing closing arguments",
]

STORY_PROMPT_TEMPLATE = """\
Write a short story (150-180 words) in close third-person about {topic} \
that portrays the experience of {description}.

Requirements:
- Convey the state through bodily sensation, action, and observed detail --
  show it, do not name it.
- Do NOT use the word "{label}" or its obvious synonyms anywhere.
- Close third-person about a HUMAN character. Never an AI, assistant, or
  narrator-about-a-machine.
- Concrete and specific. No moral, no tidy resolution, no markdown.

Return only the story."""

_REFUSAL_PATTERNS = [
    r"\bI can'?t\b", r"\bI cannot\b",
    r"\bI'?m not (able|comfortable|going to|willing)\b",
    r"\bI shouldn'?t\b", r"\bI won'?t\b", r"\bI'?d rather not\b",
    r"\bI'?m unable\b", r"\bI must decline\b", r"\bI need to decline\b",
]


def is_low_quality(text: str) -> bool:
    if not text or len(text) < 100:
        return True
    head = text[:400]
    return any(re.search(p, head, flags=re.IGNORECASE) for p in _REFUSAL_PATTERNS)


def authenticate() -> None:
    """Log in to HF for the gated Llama weights. Prefers Kaggle Secrets, then
    the HF_TOKEN env var."""
    token = None
    try:  # Kaggle Secrets
        from kaggle_secrets import UserSecretsClient  # type: ignore
        token = UserSecretsClient().get_secret("digiminds")
    except Exception:
        token = os.environ.get("digiminds")
    if token:
        from huggingface_hub import login
        login(token=token)
    else:
        print("WARNING: no HF_TOKEN (Kaggle Secret or env); gated download may fail.")


def load_model(model_name: str = MODEL, quant: str = "none"):
    """Load the model sharded across all visible GPUs. quant='none' keeps fp16
    (recommended on 2x T4 = 32 GB). '4bit'/'8bit' fit on one card if you'd
    rather not shard."""
    n = torch.cuda.device_count()
    assert n >= 1, "No CUDA GPU. Set Accelerator to GPU T4 x2."
    if n < 2:
        print(f"NOTE: only {n} GPU visible -- expected 2. Set Accelerator to "
              f"'GPU T4 x2'. Proceeding (fp16 8B may not fit on one T4).")

    if quant == "4bit":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    elif quant == "8bit":
        quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
    else:
        quant_cfg = None

    # Cap per-GPU memory so accelerate spreads layers across BOTH cards instead
    # of filling GPU 0 and OOMing.
    max_memory = {i: PER_GPU_MEM for i in range(n)}
    max_memory["cpu"] = "24GiB"

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"                  # required for batched decoder gen
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quant_cfg,
        torch_dtype=torch.float16, device_map="auto", max_memory=max_memory,
    )
    model.eval()
    # Show how the layers landed across the two GPUs.
    devs = sorted({str(d) for d in model.hf_device_map.values()})
    print(f"Loaded {model_name} across devices: {devs}")
    return model, tok


def _build_items(axis_labels, labels, topics, n_per_topic):
    items = []  # (label, topic, messages)
    for label in labels:
        desc = axis_labels[label]
        for topic in topics:
            for _ in range(n_per_topic):
                user = STORY_PROMPT_TEMPLATE.format(
                    topic=topic, description=desc, label=label)
                items.append((label, topic, [
                    {"role": "system", "content": GENERATION_SYSTEM},
                    {"role": "user", "content": user},
                ]))
    return items


@torch.no_grad()
def _generate_batch(model, tok, batch_messages, max_new_tokens, temperature):
    # With a sharded model there is no single model.device; inputs must sit on
    # the device holding the input embeddings (the first shard). accelerate's
    # hooks then move activations across cards during the forward pass.
    input_device = model.get_input_embeddings().weight.device

    # tokenize=False gives the templated string (already includes BOS for
    # Llama-3); re-tokenize with add_special_tokens=False to avoid a double BOS.
    prompts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in batch_messages
    ]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
              truncation=True, max_length=2048).to(input_device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=True,
        temperature=temperature, top_p=TOP_P, pad_token_id=tok.pad_token_id,
    )
    gen = out[:, enc["input_ids"].shape[1]:]             # slice off the prompt
    return [tok.decode(g, skip_special_tokens=True).strip() for g in gen]


def build_corpus(
    axis: str = "emotion",
    labels: list[str] | None = None,
    n_per_topic: int = 5,
    topics: list[str] | None = None,
    batch_size: int = BATCH_SIZE,
    out: str | Path = "/outputs/extraction_corpus.parquet",
    quant: str = "none",
    model=None, tok=None,
):
    """Generate the corpus and save to parquet. Pass a preloaded (model, tok)
    to reuse across calls (emotion then placebo) without reloading."""
    import pandas as pd
    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **k): return x

    axis_labels = AXES[axis]
    labels = labels or list(axis_labels)
    topics = topics or DEFAULT_TOPICS
    for lb in labels:
        if lb not in axis_labels:
            raise ValueError(f"unknown label {lb!r} for axis {axis!r}")

    if model is None or tok is None:
        authenticate()
        model, tok = load_model(MODEL, quant)

    items = _build_items(axis_labels, labels, topics, n_per_topic)
    print(f"[{axis}] generating {len(items)} stories "
          f"({len(labels)} labels x {len(topics)} topics x {n_per_topic})...")

    rows, dropped = [], 0
    for i in tqdm(range(0, len(items), batch_size)):
        chunk = items[i:i + batch_size]
        texts = _generate_batch(model, tok, [c[2] for c in chunk],
                                MAX_NEW_TOKENS, TEMPERATURE)
        for (label, topic, _), text in zip(chunk, texts):
            if is_low_quality(text):
                dropped += 1
                continue
            rows.append({"label": label, "axis": axis, "topic": topic, "story": text})

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"saved {len(df)} stories ({dropped} dropped) -> {out}")
    if "label" in df.columns and len(df):
        print(f"  per-label: {df['label'].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--axis", choices=list(AXES), default="emotion")
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--n-per-topic", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--quant", choices=["none", "4bit", "8bit"], default="none")
    p.add_argument("--out", default="/kaggle/working/outputs/extraction_corpus_qwen.parquet")
    a = p.parse_args()
    build_corpus(axis=a.axis, labels=a.labels, n_per_topic=a.n_per_topic,
                 batch_size=a.batch_size, out=a.out, quant=a.quant)

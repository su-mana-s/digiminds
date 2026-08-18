from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# try:
#     from kaggle_secrets import UserSecretsClient
#     from huggingface_hub import login
#     secrets = UserSecretsClient()
#     token = secrets.get_secret("digiminds")
#     print("Token loaded:", bool(token))
#     login(token=token)
# except Exception:
#     print("WARNING: no HF_TOKEN (Kaggle Secret or env); gated")


MODEL = "qwen/Qwen2.5-7B-Instruct"
DEFAULT_LAYERS = list(range(14, 22))   # mid-late layers; emotion concepts stable
MIN_TOKEN_OFFSET = 50                  # skip early tokens (haven't absorbed content)
PER_GPU_MEM = "13GiB"                  # cap per card so layers spread across both T4s
BATCH_SIZE = 8                         # forward-pass batch; lower on OOM
NOISE_FLOOR_SPLITS = 5                 # random split-half repeats for the noise floor


def authenticate() -> None:
    token = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        token = UserSecretsClient().get_secret("digiminds")   # matches corpus builder
    except Exception:
        token = os.environ.get("digiminds")
    if token:
        from huggingface_hub import login
        login(token=token)
    else:
        print("WARNING: no HF_TOKEN; gated model download may fail.")


def load_model(model_name: str = MODEL):
    n = torch.cuda.device_count()
    assert n >= 1, "No CUDA GPU. Set Accelerator to GPU T4 x2."
    if n < 2:
        print(f"NOTE: only {n} GPU visible -- expected 2 (GPU T4 x2).")
    max_memory = {i: PER_GPU_MEM for i in range(n)}
    max_memory["cpu"] = "24GiB"

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"          # feature extraction; pooling uses the mask
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16,
        device_map="auto", max_memory=max_memory,
    )
    model.eval()
    devs = sorted({str(d) for d in model.hf_device_map.values()})
    print(f"Loaded {model_name} across devices: {devs}")
    return model, tok


def _decoder_layers(model):
    for attr in ("model", "base_model"):
        m = getattr(model, attr, None)
        if m is not None and hasattr(m, "layers"):
            return m.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Could not locate decoder layers (expected model.model.layers).")


@torch.no_grad()
def capture_activations(
    model, tok, texts: list[str], layers: list[int],
    batch_size: int = BATCH_SIZE, min_offset: int = MIN_TOKEN_OFFSET,
) -> dict[int, torch.Tensor]:
    """Mean-pooled residual stream per layer. Returns {layer: (n_texts, hidden)}."""
    dec_layers = _decoder_layers(model)
    input_device = model.get_input_embeddings().weight.device
    captured: dict[int, torch.Tensor] = {}

    def make_hook(L):
        def hook(_module, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[L] = h.detach().float().cpu()
        return hook

    handles = [dec_layers[L].register_forward_hook(make_hook(L)) for L in layers]
    per_layer: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    try:
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                      max_length=1024, add_special_tokens=True).to(input_device)
            captured.clear()
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                  use_cache=False)
            mask = enc["attention_mask"].bool().cpu()
            for b in range(len(chunk)):
                real = mask[b]
                n_real = int(real.sum().item())
                start = min(min_offset, max(n_real - 1, 0))
                for L in layers:
                    h = captured[L][b][real]
                    per_layer[L].append(h[start:].mean(dim=0))
            if (i + batch_size) % 40 == 0 or i + batch_size >= len(texts):
                print(f"    {min(i + batch_size, len(texts))}/{len(texts)}")
    finally:
        for hd in handles:
            hd.remove()
    return {L: torch.stack(per_layer[L]) for L in layers}


def compute_vectors(
    acts_by_label: dict[str, dict[int, torch.Tensor]],
    layers: list[int], reference: str,
) -> dict[str, dict[int, torch.Tensor]]:
    vectors: dict[str, dict[int, torch.Tensor]] = {}
    for label, acts in acts_by_label.items():
        if label == reference:
            continue
        vectors[label] = {
            L: acts[L].mean(dim=0) - acts_by_label[reference][L].mean(dim=0)
            for L in layers
        }
    return vectors


def split_half_noise_floor(
    acts_by_label: dict[str, dict[int, torch.Tensor]],
    layers: list[int], reference: str, n_splits: int = NOISE_FLOOR_SPLITS,
) -> None:
    print("\nSplit-half noise floor (mean cosine over "
          f"{n_splits} random splits; higher = more stable direction):")
    ref = acts_by_label[reference]
    for label, acts in acts_by_label.items():
        if label == reference:
            continue
        per_layer_cos: dict[int, float] = {L: 0.0 for L in layers}
        for _ in range(n_splits):
            n = acts[layers[0]].shape[0]
            idx = list(range(n))
            random.shuffle(idx)
            a, b = idx[: n // 2], idx[n // 2:]
            rn = ref[layers[0]].shape[0]
            ridx = list(range(rn))
            random.shuffle(ridx)
            ra, rb = ridx[: rn // 2], ridx[rn // 2:]
            for L in layers:
                va = acts[L][a].mean(0) - ref[L][ra].mean(0)
                vb = acts[L][b].mean(0) - ref[L][rb].mean(0)
                per_layer_cos[L] += torch.cosine_similarity(
                    va, vb, dim=0).item() / n_splits
        summary = " ".join(f"L{L}:{per_layer_cos[L]:.2f}" for L in layers)
        print(f"  {label:<14} {summary}")


def load_corpus(path: Path, axis: str | None, n_per_label: int,
                seed: int = 0, intensity: str | None = None):
    """Loads the corpus, optionally filtered to one intensity level.

    Filtering keeps rows matching `intensity` PLUS rows with no intensity at
    all (neutral/placebo, where intensity is None/NaN) -- those axes are
    never intensity-qualified, so they're unaffected by this filter.

    Shuffles before truncating to n_per_label -- taking the first N rows in
    file order silently biases toward whichever topics were generated first.
    """
    import pandas as pd
    df = pd.read_parquet(path)
    if axis and "axis" in df.columns:
        df = df[df["axis"] == axis]
    if df.empty:
        raise ValueError(f"No rows in {path} for axis={axis!r}.")

    if intensity is not None and "intensity" in df.columns:
        df = df[(df["intensity"] == intensity) | (df["intensity"].isna())]
        if df.empty:
            raise ValueError(f"No rows left after filtering intensity={intensity!r}.")

    print("Topics available per label (before sampling):")
    print(df.groupby("label")["topic"].nunique().to_string())

    rng = random.Random(seed)
    stories_by_label: dict[str, list[str]] = {}
    for label, grp in df.groupby("label"):
        stories = grp["story"].tolist()
        topics = grp["topic"].tolist()
        paired = list(zip(stories, topics))
        rng.shuffle(paired)
        sampled = paired[:n_per_label]
        stories_by_label[str(label)] = [s for s, _ in sampled]

        n_topics_total = grp["topic"].nunique()
        n_topics_sampled = len({t for _, t in sampled})
        print(f"  {label:<14} sampled {len(sampled)}/{len(stories)} stories, "
              f"covering {n_topics_sampled}/{n_topics_total} topics")

    return stories_by_label


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path,
                   default=Path("/kaggle/working/outputs/extraction_corpus_qwen.parquet"))
    p.add_argument("--axis", default="emotion",
                   help="Filter the corpus to this axis (if it has an axis column).")
    p.add_argument("--reference-label", default="neutral",
                   help="Contrast pole. emotion->'neutral'; placebo->'casual'.")
    p.add_argument("--intensity", default=None,
                   choices=[None, "strongly", "mildly", "weakly"],
                   help="Filter emotion rows to this intensity only. "
                        "Neutral/placebo rows (no intensity) are unaffected.")
    p.add_argument("--layers", nargs="+", type=int, default=DEFAULT_LAYERS)
    p.add_argument("--n-per-label", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--output", type=Path,
                   default=Path("outputs/library_emotion_qwen.pt"))

    # --- EDIT THIS LIST DIRECTLY FOR YOUR NOTEBOOK RUN ---
    # n-per-label = 150: with --intensity strongly, emotions have exactly
    # 30 topics x 5 samples = 150 rows available, matching neutral/placebo
    # exactly (no more 3:1 imbalance from the full intensity-mixed corpus).
    args = p.parse_args(args=[
        "--corpus", "/kaggle/working/outputs/extraction_corpus_qwen.parquet",
        "--axis", "emotion",
        "--reference-label", "neutral",
        # "--n-per-label", "150",
        "--output", "/kaggle/working/library_emotion_qwen.pt",
    ])

    print(f"axis={args.axis}  reference={args.reference_label}  "
          f"intensity={args.intensity}")

    stories_by_label = load_corpus(args.corpus, args.axis, args.n_per_label,
                                   intensity=args.intensity)
    labels = list(stories_by_label)
    if args.reference_label not in labels:
        raise ValueError(f"reference label {args.reference_label!r} not in corpus "
                         f"labels {labels}.")
    print(f"\nCorpus: {args.corpus}  axis={args.axis}  reference={args.reference_label}")
    for lb in labels:
        print(f"  {lb}: {len(stories_by_label[lb])} stories")
    print(f"Layers: {args.layers}\n")

    authenticate()
    model, tok = load_model(MODEL)

    print("\nCapturing activations (per-layer, mean-pooled)...")
    acts_by_label: dict[str, dict[int, torch.Tensor]] = {}
    for label, stories in stories_by_label.items():
        print(f"  {label}:")
        acts_by_label[label] = capture_activations(
            model, tok, stories, args.layers, args.batch_size)

    print("\nComputing diff-in-means vectors per layer...")
    vectors = compute_vectors(acts_by_label, args.layers, args.reference_label)

    L_lo, L_mid, L_hi = args.layers[0], args.layers[len(args.layers) // 2], args.layers[-1]
    print(f"\nVector norms (L{L_lo} / L{L_mid} / L{L_hi}):")
    for label, vs in vectors.items():
        print(f"  {label:<14} {vs[L_lo].norm():.2f} / {vs[L_mid].norm():.2f} / "
              f"{vs[L_hi].norm():.2f}")

    split_half_noise_floor(acts_by_label, args.layers, args.reference_label)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "vectors": vectors,
        "layers": args.layers,
        "probe_layer": max(args.layers),
        "reference_label": args.reference_label,
        "axis": args.axis,
        "intensity": args.intensity,
        "model": MODEL,
        "min_token_offset": MIN_TOKEN_OFFSET,
        "n_per_label": args.n_per_label,
        "layer_convention": "output of decoder block L (hook on model.model.layers[L])",
        "format_version": 1,
    }
    torch.save(payload, args.output)
    print(f"\nSaved library to {args.output}")


if __name__ == "__main__":
    main()
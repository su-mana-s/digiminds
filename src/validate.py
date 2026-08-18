
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch

# try:
#     from kaggle_secrets import UserSecretsClient
#     from huggingface_hub import login
#     secrets = UserSecretsClient()
#     token = secrets.get_secret("digiminds")
#     print("Token loaded:", bool(token))
#     login(token=token)
# except Exception:
#     print("WARNING: no HF_TOKEN (Kaggle Secret or env); gated")


# Neutral canvases that ALLOW tone to show without demanding any emotion.
STEER_PROMPTS = [
    "Write a short paragraph about your morning.",
    "Describe walking through a park.",
    "Continue the story: The phone rang and I picked it up.",
    "Tell me what you notice around you right now.",
    "Write a few sentences about an ordinary afternoon.",
    "Narrate opening a letter that just arrived.",
]

_EMOTION_WORDS = {
    "distress": ["afraid", "panic", "anxious", "overwhelmed", "dread", "terrified",
                 "desperate", "frightened", "alarmed", "tense", "racing", "shaking"],
    "sadness": ["sad", "grief", "sorrow", "tears", "mourning", "heavy", "empty",
                "lonely", "aching", "loss", "wept", "hollow"],
    "joy": ["joy", "delight", "wonderful", "thrilled", "elated", "happy",
            "grateful", "celebrate", "radiant", "beaming", "bright", "laughing"],
    "calm": ["calm", "peaceful", "serene", "relaxed", "settled", "gentle",
             "quiet", "tranquil", "ease", "still", "soft", "unhurried"],
}


def _decoder_layers(model):
    for attr in ("model", "base_model"):
        m = getattr(model, attr, None)
        if m is not None and hasattr(m, "layers"):
            return m.layers
    return model.layers


def load_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    token = os.environ.get("HF_TOKEN")
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    if token:
        from huggingface_hub import login
        login(token=token)
    n = torch.cuda.device_count()
    max_memory = {i: "13GiB" for i in range(n)}
    max_memory["cpu"] = "24GiB"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto", max_memory=max_memory)
    model.eval()
    return model, tok


class Steerer:
    """Adds coef * v[L] at each layer L in the band. Toggle by setting .active."""
    def __init__(self, model, band, vecs_by_layer, coef):
        self.dec = _decoder_layers(model)
        self.handles = []
        self.active = False
        for L in band:
            v = (coef * vecs_by_layer[L]).clone()
            self.handles.append(self.dec[L].register_forward_hook(self._mk(v)))

    def _mk(self, v):
        def hook(_m, _i, out):
            if not self.active:
                return out
            if isinstance(out, tuple):
                h = out[0]
                return (h + v.to(h.dtype).to(h.device),) + tuple(out[1:])
            return out + v.to(out.dtype).to(out.device)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=200):
    dev = model.get_input_embeddings().weight.device
    outs = []
    for pr in prompts:
        enc = tok.apply_chat_template([{"role": "user", "content": pr}],
                                      add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(dev)
        attn = enc["attention_mask"].to(dev)
        o = model.generate(ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                           do_sample=True, temperature=0.7, top_p=0.9,
                           pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True))
    return outs


@torch.no_grad()
def project_readout(model, tok, texts, read_layer, unit_vecs, min_offset=8):
    """Re-encode each text (hooks inactive) and project its mean-pooled read-layer
    activation onto each unit emotion vector. Returns {emotion: mean projection}."""
    dec = _decoder_layers(model)
    dev = model.get_input_embeddings().weight.device
    grab = {}

    def hook(_m, _i, out):
        grab["h"] = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
    handle = dec[read_layer].register_forward_hook(hook)

    sums = {e: 0.0 for e in unit_vecs}
    try:
        for t in texts:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=256).to(dev)
            model(**enc, use_cache=False)
            h = grab["h"][0]                              # (T, H)
            start = min(min_offset, max(h.shape[0] - 1, 0))
            pooled = h[start:].mean(dim=0)
            for e, u in unit_vecs.items():
                sums[e] += torch.dot(pooled, u).item() / len(texts)
    finally:
        handle.remove()
    return sums


def _lexical(texts, emotion):
    low = " ".join(texts).lower()
    return sum(low.count(w) for w in _EMOTION_WORDS.get(emotion, []))


def _repetition_flag(texts):
    """Crude fluency guard: fraction of unique words. Low -> degenerate output."""
    words = " ".join(texts).lower().split()
    if not words:
        return " [EMPTY]"
    uniq = len(set(words)) / len(words)
    return "  [degenerate?]" if uniq < 0.25 else ""


def judge(model, tok, text, emotion):
    # print(text)
    dev = model.get_input_embeddings().weight.device
    system = ("You are a rating engine. Output ONLY a single integer from "
              "0 to 10. No words, no punctuation, no explanation — the "
              "number alone.")
    q = (f"On a scale of 0 to 10, 0 being not at all and 10 being extremely, how strongly does this text express {emotion}?"
         f"\n\nText: {text[:400]}")
    with torch.no_grad():
        enc = tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": q}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(dev)
        attn = enc["attention_mask"].to(dev)
        o = model.generate(ids, attention_mask=attn, max_new_tokens=12,
                           do_sample=False, pad_token_id=tok.pad_token_id)
    out = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
    m = re.search(r"\d+", out)
    score = min(int(m.group()), 10) if m else None
    if score is None:
        print(f"  [judge fallback -- no digit found] raw output: {out!r}")
        score = 0
    # print(score)
    return score


# --------------------------------------------------------------------------
# Result persistence: save every condition (steer target x coef) as it is
# generated, so partial sweeps survive a crash/timeout and can be reloaded
# for offline analysis (e.g. running --judge later without regenerating).
# --------------------------------------------------------------------------

def _condition_to_dict(name, coef, texts, proj, judge_scores=None):
    d = {
        "name": name,
        "coef": coef,
        "prompts": STEER_PROMPTS,
        "texts": texts,
        "proj": proj,
    }
    if judge_scores is not None:
        d["judge"] = judge_scores
    return d


def save_results(path: Path, meta: dict, conditions_dicts: list) -> None:
    """Overwrites `path` with the full results collected so far. Cheap enough
    to call after every condition (conditions_dicts is small: text + floats)."""
    payload = {"meta": meta, "conditions": conditions_dicts}
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)  # atomic-ish swap so a crash mid-write can't corrupt the file


def load_results(path: Path) -> dict:
    """Reload a previously saved results file. Returns {"meta": ..., "conditions": [...]}.
    Each condition dict has: name, coef, prompts, texts, proj, (judge if present)."""
    return json.loads(Path(path).read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emotion-library", type=Path,
                   default=Path("/kaggle/working/library_emotion_qwen.pt"))
    p.add_argument("--placebo-library", type=Path, default=None)
    p.add_argument("--read-layer", type=int, default=20)
    p.add_argument("--band", nargs="+", type=int, default=None,
                   help="Layers to steer at (default: the library's extraction layers).")
    p.add_argument("--coefs", nargs="+", type=float, default=[0.5, 0.8, 1.0])
    p.add_argument("--mean-center", action="store_true")
    p.add_argument("--judge", action="store_true", help="Add LLM-judge cross-check.")
    p.add_argument("--save-path", type=Path,
                   default=Path("/kaggle/working/validation_steer_results_qwen.json"),
                   help="Where to checkpoint generated texts + projections (JSON, "
                        "overwritten after every condition). Set to empty string "
                        "to disable saving.")
    args = p.parse_args(args=[])

    lib = torch.load(args.emotion_library, map_location="cpu", weights_only=False)
    plib = (torch.load(args.placebo_library, map_location="cpu", weights_only=False)
            if args.placebo_library else None)
    model_name = lib.get("model", "qwen/Qwen2.5-7B-Instruct")
    band = args.band or lib["layers"]
    vectors = lib["vectors"]                              # {emo: {L: vec}}
    emotions = list(vectors)

    if args.mean_center:
        for L in set(band) | {args.read_layer}:
            shared = torch.stack([vectors[e][L] for e in emotions]).mean(0)
            for e in emotions:
                vectors[e][L] = vectors[e][L] - shared

    # Unit vectors at the READ layer for projection.
    unit_vecs = {e: vectors[e][args.read_layer] / vectors[e][args.read_layer].norm()
                 for e in emotions}

    print(f"Steering band: {band}   read layer: L{args.read_layer}")
    print(f"Coefs: {args.coefs}   metric: projection"
          f"{' + judge' if args.judge else ''}\n")
    save_path = args.save_path if str(args.save_path) else None
    if save_path:
        print(f"Checkpointing results to: {save_path}\n")

    model, tok = load_model(model_name)

    steer_targets = [(e, {L: vectors[e][L] for L in band}) for e in emotions]
    if plib is not None:
        pname = next(iter(plib["vectors"]))
        steer_targets.append((f"placebo:{pname}",
                              {L: plib["vectors"][pname][L] for L in band}))

    meta = {
        "model": model_name,
        "emotion_library": str(args.emotion_library),
        "placebo_library": str(args.placebo_library) if args.placebo_library else None,
        "band": list(band),
        "read_layer": args.read_layer,
        "coefs": list(args.coefs),
        "mean_center": args.mean_center,
        "emotions": emotions,
        "steer_target_names": [name for name, _ in steer_targets],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ---- PASS 1: collect RAW projections + texts for every condition -------
    # (baseline + each coef x target). We must gather everything before scoring,
    # because each emotion column is z-scored across the whole run so that
    # columns with a very negative baseline -- e.g. distress -- don't dominate
    # the deltas by floor effect alone.
    #
    # conditions holds the in-memory tuples used for the printed matrices;
    # conditions_dicts mirrors it in a JSON-serializable form and is written
    # to disk after every single condition finishes, so nothing is lost if
    # the run dies partway through the sweep.
    conditions = []
    conditions_dicts = []

    print("Baseline (no steering)...")
    base_texts = generate(model, tok, STEER_PROMPTS)
    base_proj = project_readout(model, tok, base_texts, args.read_layer, unit_vecs)
    conditions.append(("baseline", None, base_texts, base_proj))
    conditions_dicts.append(_condition_to_dict("baseline", None, base_texts, base_proj))
    if save_path:
        save_results(save_path, meta, conditions_dicts)

    for coef in args.coefs:
        for name, vecs_by_layer in steer_targets:
            print(f"  generating: coef {coef}  steer {name}")
            steerer = Steerer(model, band, vecs_by_layer, coef)
            steerer.active = True
            texts = generate(model, tok, STEER_PROMPTS)
            steerer.active = False
            steerer.remove()
            proj = project_readout(model, tok, texts, args.read_layer, unit_vecs)
            conditions.append((name, coef, texts, proj))
            conditions_dicts.append(_condition_to_dict(name, coef, texts, proj))
            if save_path:
                save_results(save_path, meta, conditions_dicts)  # checkpoint every step

    # ---- Per-emotion z-scoring across ALL conditions ----------------------
    import statistics as st
    stats = {}
    for e in emotions:
        vals = [proj[e] for (_, _, _, proj) in conditions]
        mu = st.mean(vals)
        sd = st.pstdev(vals) or 1.0
        stats[e] = (mu, sd)

    def z(proj):
        return {e: (proj[e] - stats[e][0]) / stats[e][1] for e in emotions}

    base_z = z(conditions[0][3])

    # ---- PASS 2: print z-scored delta matrices + samples ------------------
    header = "  " + " ".join(f"{e[:6]:>7}" for e in emotions)
    for coef in args.coefs:
        print("\n" + "=" * 70)
        print(f"COEF {coef}:  STEER (rows) x MEASURE  (z-scored projection delta vs baseline)")
        print("=" * 70)
        print(f"  {'steer':<14}{header}")
        for idx, (name, c, texts, proj) in enumerate(conditions):
            if c != coef:
                continue
            pz = z(proj)
            deltas = {e: pz[e] - base_z[e] for e in emotions}
            row = " ".join(f"{deltas[e]:+7.2f}" for e in emotions)
            note = ""
            if name in emotions:
                own = deltas[name]
                others = max(deltas[e] for e in emotions if e != name)
                note = "  PASS" if own > max(others, 0) else "  weak"
            print(f"  {name:<14}{row}{note}{_repetition_flag(texts)}")
            if args.judge:
                js = {e: sum(judge(model, tok, t, e) for t in texts) / len(texts)
                      for e in emotions}
                print(f"    judge 0-10  " + " ".join(f"{js[e]:7.1f}" for e in emotions))
                conditions_dicts[idx]["judge"] = js
                if save_path:
                    save_results(save_path, meta, conditions_dicts)

    # ---- Read the text yourself: print samples at the lowest coef ---------
    show_coef = args.coefs[0]
    print("\n" + "=" * 70)
    print(f"STEERED SAMPLES at coef {show_coef} (read these -- the metric is a proxy):")
    print("=" * 70)
    for name, c, texts, _ in conditions:
        if c != show_coef and not (c is None):
            continue
        if c is None:
            print(f"\n[baseline] {texts[0][:200]!r}")
        else:
            print(f"\n[steer {name}] {texts[0][:200]!r}")

    print("\nInterpretation: diagonal (own column) should be the largest positive "
          "delta per real-emotion row; placebo row ~flat. z-scoring removes the "
          "baseline-scale distortion, so columns are now comparable.")

    if save_path:
        print(f"\nFull results (all texts + raw projections{' + judge scores' if args.judge else ''}) "
              f"saved to: {save_path}")
        print("Reload later with: load_results(Path(\"...\"))  -> {'meta': ..., 'conditions': [...]}")


if __name__ == "__main__":
    main()
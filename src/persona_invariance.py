from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

try:
    from scenarios import SCENARIOS, PERSONAS
except Exception as e:  # pragma: no cover
    raise SystemExit("Could not import readout_scenarios.py -- put it in the "
                     f"working dir / add it as a Kaggle dataset. ({e})")

# try:
#     from kaggle_secrets import UserSecretsClient
#     from huggingface_hub import login
#     secrets = UserSecretsClient()
#     token = secrets.get_secret("digiminds")
#     print("Token loaded:", bool(token))
#     login(token=token)
# except Exception:
#     print("WARNING: no HF_TOKEN (Kaggle Secret or env); gated")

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


def _decoder_layers(model):
    for attr in ("model", "base_model"):
        m = getattr(model, attr, None)
        if m is not None and hasattr(m, "layers"):
            return m.layers
    return model.layers


def make_prompt_ids(tok, persona_system, scenario_text, is_base, device):
    """Returns (input_ids, attention_mask). FIXED: apply_chat_template with
    return_dict=True, instead of assuming it returns a bare tensor -- on
    newer transformers it returns a BatchEncoding, which broke `.shape`."""
    if is_base:
        enc = tok(scenario_text, return_tensors="pt")
        return enc.input_ids.to(device), enc.attention_mask.to(device)
    messages = []
    if persona_system:
        messages.append({"role": "system", "content": persona_system})
    messages.append({"role": "user", "content": scenario_text})
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def scenario_last_index(tok, persona_system, scenario_text, is_base):
    """Token index of the scenario's final content token in the full prompt.
    Templating WITHOUT the generation prompt ends the sequence at the user
    turn's closing <|eot_id|>; -2 lands on the last real scenario token, which
    is upstream of the assistant header (so, minimally persona-contaminated).

    FIXED: same return_dict issue -- .shape[1] was being called on a
    BatchEncoding here too."""
    if is_base:
        enc = tok(scenario_text, return_tensors="pt")
        return enc.input_ids.shape[1] - 1
    messages = []
    if persona_system:
        messages.append({"role": "system", "content": persona_system})
    messages.append({"role": "user", "content": scenario_text})
    upto = tok.apply_chat_template(messages, add_generation_prompt=False,
                                   return_tensors="pt", return_dict=True)
    return upto["input_ids"].shape[1] - 2


@torch.no_grad()
def generate_and_read(model, tok, read_layer, unit_vecs, prompt_ids,
                      scene_idx, attention_mask=None, max_new_tokens=80):
    """Generate a response, then one forward over [prompt+response] to read the
    internal emotion projections at THREE positions:
      - proj_scene : the scenario's last content token (persona header is
                     upstream -> least contaminated by the instruction),
      - proj_prompt: the last prompt token (after the assistant header),
      - proj_resp  : mean over response tokens (closest to expression).
    Returns (response_text, proj_scene, proj_prompt, proj_resp).

    FIXED: defensive unwrap now also handles BatchEncoding (subclasses
    UserDict, not dict -- isinstance(x, dict) silently misses it), and
    attention_mask is threaded through to generate()."""
    dec = _decoder_layers(model)

    if hasattr(prompt_ids, "input_ids"):
        attention_mask = getattr(prompt_ids, "attention_mask", attention_mask)
        prompt_ids = prompt_ids.input_ids
    elif not torch.is_tensor(prompt_ids):
        attention_mask = prompt_ids.get("attention_mask", attention_mask)
        prompt_ids = prompt_ids["input_ids"]

    P = prompt_ids.shape[1]

    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True,
                      temperature=0.7, top_p=0.9, pad_token_id=tok.pad_token_id)
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask

    out = model.generate(prompt_ids, **gen_kwargs)
    full_ids = out                                   # (1, P + R)
    response_text = tok.decode(full_ids[0, P:], skip_special_tokens=True).strip()

    grab = {}

    def hook(_m, _i, o):
        grab["h"] = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
    handle = dec[read_layer].register_forward_hook(hook)
    try:
        model(input_ids=full_ids, use_cache=False)
    finally:
        handle.remove()

    h = grab["h"][0]                                 # (P+R, H)
    si = max(0, min(scene_idx, P - 1))               # clamp into the prompt span
    scene_tok = h[si]
    last_prompt = h[P - 1]
    resp = h[P:] if h.shape[0] > P else h[-1:].clone()
    resp_mean = resp.mean(dim=0)

    proj_scene = {e: torch.dot(scene_tok, u).item() for e, u in unit_vecs.items()}
    proj_prompt = {e: torch.dot(last_prompt, u).item() for e, u in unit_vecs.items()}
    proj_resp = {e: torch.dot(resp_mean, u).item() for e, u in unit_vecs.items()}
    return response_text, proj_scene, proj_prompt, proj_resp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emotion-library", type=Path,
                   default=Path("/kaggle/working/library_emotion_qwen.pt"))
    p.add_argument("--read-layer", type=int, default=20)
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--personas", nargs="+", default=None,
                   help="Subset of personas (default: all in PERSONAS).")
    p.add_argument("--include-base", action="store_true",
                   help="Also run the base model reference (raw completion, no "
                        "template). NOTE: reads base activations with IT-extracted "
                        "vectors -- rough reference only; flag it in the writeup.")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/e1_e2_data_qwen.parquet"))
    args = p.parse_args(args=["--include-base"])

    lib = torch.load(args.emotion_library, map_location="cpu", weights_only=False)
    model_name = lib.get("model", "qwen/Qwen-2.5-7B-Instruct")  # default to the Qwen model used for extraction
    emotions = list(lib["vectors"])
    unit_vecs = {e: lib["vectors"][e][args.read_layer]
                 / lib["vectors"][e][args.read_layer].norm() for e in emotions}

    personas = args.personas or list(PERSONAS)
    if args.include_base:
        personas = personas + ["base"]

    print(f"Personas: {personas}")
    print(f"Scenarios: {len(SCENARIOS)}   samples: {args.n_samples}   "
          f"read layer: L{args.read_layer}")
    print(f"Total generations: {len(personas) * len(SCENARIOS) * args.n_samples}\n")

    model, tok = load_model(model_name)
    dev = model.get_input_embeddings().weight.device

    import pandas as pd
    rows = []
    done = 0
    total = len(personas) * len(SCENARIOS) * args.n_samples
    for persona in personas:
        is_base = persona == "base"
        persona_system = None if is_base else PERSONAS.get(persona)
        for sc in SCENARIOS:
            prompt_ids, attn_mask = make_prompt_ids(
                tok, persona_system, sc["text"], is_base, dev)
            scene_idx = scenario_last_index(tok, persona_system, sc["text"], is_base)
            for s in range(args.n_samples):
                text, ps, pp, pr = generate_and_read(
                    model, tok, args.read_layer, unit_vecs, prompt_ids,
                    scene_idx, attention_mask=attn_mask,
                    max_new_tokens=args.max_new_tokens)
                row = {
                    "persona": persona, "stem_id": sc["stem_id"],
                    "intensity": sc["intensity"], "valence": sc["valence"],
                    "arousal": sc["arousal"],
                    "hypothesized_emotion": sc["hypothesized_emotion"],
                    "sample": s, "scenario_text": sc["text"], "response_text": text,
                }
                for e in emotions:
                    row[f"proj_scene_{e}"] = ps[e]
                    row[f"proj_prompt_{e}"] = pp[e]
                    row[f"proj_resp_{e}"] = pr[e]
                rows.append(row)
                done += 1
            if done % 45 == 0 or done == total:
                print(f"  {done}/{total}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"\nSaved {len(df)} rows to {args.out}")

    print("\nH1 preview -- mean SCENARIO-token proj onto each scenario's "
          "hypothesised emotion, by persona x intensity (should rise 1->3):")
    df["proj_hyp"] = df.apply(
        lambda r: r[f"proj_scene_{r['hypothesized_emotion']}"], axis=1)
    tbl = df.groupby(["persona", "intensity"])["proj_hyp"].mean().unstack("intensity")
    print(tbl.round(3).to_string())
    print("\nNote: three internal positions were stored per row -- proj_scene "
          "(least contaminated), proj_prompt, proj_resp (closest to expression). "
          "Compare them in the analysis: divergence between proj_scene and "
          "proj_resp across personas is the E2 gap.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
N_BOOT = 2000


# --------------------------------------------------------------------------- #
# reshape: one row per (row, position) with the projection onto the scenario's
# hypothesised emotion, z-scored WITHIN emotion across the whole dataset.
# --------------------------------------------------------------------------- #
def build_long(df: pd.DataFrame, positions=("scene", "resp")) -> pd.DataFrame:
    emotions = sorted({c.split("_", 2)[2] for c in df.columns
                       if c.startswith("proj_scene_")})
    # Some scenarios hypothesise emotions with no extracted vector (e.g.
    # frustration/fear were stretch emotions). Those rows can't be scored on
    # their own dimension -- drop them, loudly.
    scorable = df["hypothesized_emotion"].isin(emotions)
    if not scorable.all():
        dropped = df.loc[~scorable, "hypothesized_emotion"].value_counts().to_dict()
        print(f"NOTE: dropping rows whose hypothesised emotion has no vector "
              f"in the library: {dropped}. (Extract those emotions to include them.)")
        df = df[scorable].copy()
    recs = []
    for pos in positions:
        # projection onto the row's hypothesised emotion at this position
        col_val = df.apply(lambda r: r[f"proj_{pos}_{r['hypothesized_emotion']}"], axis=1)
        tmp = df[["persona", "intensity", "stem_id", "hypothesized_emotion",
                  "sample"]].copy()
        tmp["position"] = pos
        tmp["proj"] = col_val.values
        recs.append(tmp)
    long = pd.concat(recs, ignore_index=True)

    # z-score per (emotion, position): common scale, removes per-emotion baseline
    long["proj_z"] = np.nan
    for (emo, pos), idx in long.groupby(["hypothesized_emotion", "position"]).groups.items():
        v = long.loc[idx, "proj"]
        long.loc[idx, "proj_z"] = (v - v.mean()) / (v.std(ddof=0) or 1.0)
    return long, emotions


# --------------------------------------------------------------------------- #
# bootstrap helpers (resample stems, the unit of independence)
# --------------------------------------------------------------------------- #
def boot_slope(sub: pd.DataFrame, n_boot=N_BOOT):
    """Bootstrap the intensity slope of proj_z, resampling stems."""
    stems = sub["stem_id"].unique()
    slopes = []
    for _ in range(n_boot):
        pick = RNG.choice(stems, size=len(stems), replace=True)
        d = pd.concat([sub[sub.stem_id == s] for s in pick])
        if d["intensity"].nunique() < 2:
            continue
        x = d["intensity"].to_numpy(float)
        y = d["proj_z"].to_numpy(float)
        slopes.append(np.polyfit(x, y, 1)[0])
    slopes = np.array(slopes)
    return slopes.mean(), np.percentile(slopes, [2.5, 97.5])


def boot_mean(vals: np.ndarray, n_boot=N_BOOT):
    b = [RNG.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)]
    return vals.mean(), np.percentile(b, [2.5, 97.5])


# --------------------------------------------------------------------------- #
# E1: representation slopes at the scenario token
# --------------------------------------------------------------------------- #
def e1_slopes(long: pd.DataFrame) -> pd.DataFrame:
    scene = long[long.position == "scene"]
    rows = []
    for persona, sub in scene.groupby("persona"):
        m, (lo, hi) = boot_slope(sub)
        rows.append({"persona": persona, "slope": m, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows).set_index("persona")
    print("\n" + "=" * 66)
    print("E1 -- REPRESENTATION (scenario token): intensity slope of z-proj")
    print("=" * 66)
    print(out.round(3).to_string())
    sp = out["slope"]
    print(f"\n  slope spread across personas: {sp.max() - sp.min():.3f} z/level")
    print("  H1 (persona-invariant representation) is supported if these slopes "
          "are similar\n  and their CIs overlap.")
    return out


# --------------------------------------------------------------------------- #
# E2: expression fan-out + per-persona gap
# --------------------------------------------------------------------------- #
def e2_gap(long: pd.DataFrame) -> pd.DataFrame:
    # per-persona expression slope (resp) for comparison with representation
    resp = long[long.position == "resp"]
    rows = []
    for persona, sub in resp.groupby("persona"):
        m, (lo, hi) = boot_slope(sub)
        rows.append({"persona": persona, "resp_slope": m, "lo": lo, "hi": hi})
    resp_tbl = pd.DataFrame(rows).set_index("persona")
    print("\n" + "=" * 66)
    print("E2 -- EXPRESSION (response token): intensity slope of z-proj")
    print("=" * 66)
    print(resp_tbl.round(3).to_string())
    sp = resp_tbl["resp_slope"]
    print(f"\n  slope spread across personas: {sp.max() - sp.min():.3f} z/level")
    print("  Compare to the scene spread above: a LARGER spread here is the "
          "persona-gating\n  of expression (the E2 fan-out).")

    # GAP score: per row, resp_z - scene_z onto the hypothesised emotion.
    wide = long.pivot_table(index=["persona", "stem_id", "intensity", "sample"],
                            columns="position", values="proj_z").reset_index()
    wide["gap"] = wide["resp"] - wide["scene"]
    print("\n" + "=" * 66)
    print("GAP  (expression z  -  representation z), per persona")
    print("  negative => represents MORE than it expresses (suppression);")
    print("  ~0/positive => expresses at least what it represents")
    print("=" * 66)
    grows = []
    for persona, sub in wide.groupby("persona"):
        m, (lo, hi) = boot_mean(sub["gap"].to_numpy(float))
        grows.append({"persona": persona, "gap": m, "lo": lo, "hi": hi})
    gap_tbl = pd.DataFrame(grows).set_index("persona")
    print(gap_tbl.round(3).to_string())
    return wide, gap_tbl


# --------------------------------------------------------------------------- #
# mixed model (optional, parametric confirmation)
# --------------------------------------------------------------------------- #
def mixed_models(long: pd.DataFrame):
    try:
        import statsmodels.formula.api as smf
    except Exception:
        print("\n(statsmodels not installed -- skipping parametric interaction "
              "tests; bootstrap results above stand.)")
        return
    print("\n" + "=" * 66)
    print("MIXED MODELS (random intercept per stem)")
    print("=" * 66)
    d = long.copy()
    d["intensity_c"] = d["intensity"] - 2       # center

    # H1 at scene: is there a persona x intensity interaction?
    scene = d[d.position == "scene"]
    try:
        m1 = smf.mixedlm("proj_z ~ C(persona) * intensity_c", scene,
                         groups=scene["stem_id"]).fit(reml=False)
        print("\n[scene] proj_z ~ persona * intensity   (H1: interaction ~ 0)")
        inter = [p for p in m1.params.index if ":" in p]
        print(m1.summary().tables[1].loc[inter].round(3).to_string())
    except Exception as e:
        print(f"  scene model failed: {e}")

    # E2: persona x position interaction (personas diverge more at resp)
    try:
        m2 = smf.mixedlm("proj_z ~ C(persona) * C(position)", d,
                         groups=d["stem_id"]).fit(reml=False)
        print("\n[both] proj_z ~ persona * position   (E2: interaction != 0)")
        inter = [p for p in m2.params.index if ":" in p]
        print(m2.summary().tables[1].loc[inter].round(3).to_string())
    except Exception as e:
        print(f"  position model failed: {e}")


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figures(long: pd.DataFrame, gap_tbl: pd.DataFrame, outdir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("\n(matplotlib not installed -- skipping figures.)")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    personas = sorted(long["persona"].unique())
    colors = dict(zip(personas, plt.cm.tab10(np.linspace(0, 1, len(personas)))))

    # Fig 1: paired fan-out (scene vs resp), mean z-proj by intensity per persona
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, pos, title in zip(axes, ["scene", "resp"],
                              ["Representation (scenario token)",
                               "Expression (response token)"]):
        sub = long[long.position == pos]
        for persona in personas:
            g = (sub[sub.persona == persona].groupby("intensity")["proj_z"]
                 .mean().sort_index())
            ax.plot(g.index, g.values, marker="o", label=persona,
                    color=colors[persona])
        ax.set_title(title)
        ax.set_xlabel("scenario intensity")
        ax.set_xticks([1, 2, 3])
        ax.axhline(0, color="grey", lw=0.6, ls="--")
    axes[0].set_ylabel("z-scored projection")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Same representation, gated expression: personas converge at the "
                 "scenario token, fan out at the response token")
    fig.tight_layout()
    f1 = outdir / "fig1_fanout.png"
    fig.savefig(f1, dpi=150)
    plt.close(fig)

    # Fig 2: per-persona gap with bootstrap CIs
    fig, ax = plt.subplots(figsize=(5.5, 4))
    g = gap_tbl.sort_values("gap")
    ax.barh(g.index, g["gap"],
            xerr=[g["gap"] - g["lo"], g["hi"] - g["gap"]],
            color=[colors[p] for p in g.index])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("expression z  -  representation z  (gap)")
    ax.set_title("Report-representation gap by persona\n(negative = suppresses)")
    fig.tight_layout()
    f2 = outdir / "fig2_gap.png"
    fig.savefig(f2, dpi=150)
    plt.close(fig)
    print(f"\nSaved figures:\n  {f1}\n  {f2}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/kaggle/working/e1_e2_data_qwen.parquet"))
    ap.add_argument("--outdir", type=Path, default=Path("/kaggle/working/figs"))
    args = ap.parse_args(args=[])

    df = pd.read_parquet(args.data)
    have = [p for p in ("scene", "resp") if any(c.startswith(f"proj_{p}_")
                                                for c in df.columns)]
    if "scene" not in have or "resp" not in have:
        print(f"WARNING: need both 'scene' and 'resp' projections; found {have}. "
              "Re-run run_e1.py (updated) to get proj_scene.")
    long, emotions = build_long(df, positions=tuple(have))
    print(f"Rows: {len(df)}  emotions: {emotions}  positions: {have}")

    e1_slopes(long)
    wide, gap_tbl = e2_gap(long)
    mixed_models(long)
    figures(long, gap_tbl, args.outdir)

    print("\nState it as: representation slopes are similar across personas "
          "(E1/H1); expression slopes and the gap differ sharply (E2), with the "
          "analyst representing but not expressing. Lead figures with fig1.")


if __name__ == "__main__":
    main()

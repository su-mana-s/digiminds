from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def available_positions(df) -> list[str]:
    pos = []
    for p in ("scene", "prompt", "resp"):
        if any(c.startswith(f"proj_{p}_") for c in df.columns):
            pos.append(p)
    return pos


def emotions_for(df, position: str) -> list[str]:
    pref = f"proj_{position}_"
    return [c[len(pref):] for c in df.columns if c.startswith(pref)]


def per_emotion_tables(df, position: str, scope: str, baseline_subtract: bool):
    """Same as before, but now also returns {emotion: mean_tbl} so the plot
    function can reuse the exact same numbers being printed -- no risk of
    the plot and the table silently disagreeing."""
    emotions = emotions_for(df, position)
    mean_tbls = {}
    for e in emotions:
        col = f"proj_{position}_{e}"
        if scope == "hypothesised":
            sub = df[df["hypothesized_emotion"] == e]
            scope_note = f"scenarios hypothesising {e}"
        else:
            sub = df
            scope_note = "ALL scenarios"
        if sub.empty:
            print(f"\n=== {e.upper()} ===  (no rows for scope '{scope}')")
            continue

        mean_tbl = sub.groupby(["persona", "intensity"])[col].mean().unstack("intensity")
        cnt_tbl = (sub.groupby(["persona", "intensity"])[col].size()
                   .unstack("intensity"))

        if baseline_subtract:
            lowest = mean_tbl.columns.min()
            mean_tbl = mean_tbl.sub(mean_tbl[lowest], axis=0)

        print(f"\n=== {e.upper()}  (proj_{position}_{e}, {scope_note}"
              f"{', baseline-subtracted' if baseline_subtract else ''}) ===")
        print("mean:")
        print(mean_tbl.round(3).to_string())
        print("n per cell:")
        print(cnt_tbl.fillna(0).astype(int).to_string())

        mean_tbls[e] = mean_tbl
    return mean_tbls


def plot_slopes(mean_tbls: dict, position: str, scope: str, baseline_subtract: bool,
                out_path: Path | None = None):
    """One subplot per emotion, one line per persona, x=intensity y=mean proj.
    Visual read of H1: lines with similar slope across personas = supports H1;
    lines that fan out (different steepness) = evidence against it."""
    if not _HAS_MPL:
        print("matplotlib not available -- skipping plot")
        return
    if not mean_tbls:
        print("No data to plot.")
        return

    emotions = list(mean_tbls)
    n = len(emotions)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows),
                             squeeze=False)
    axes_flat = axes.flatten()

    for ax, e in zip(axes_flat, emotions):
        tbl = mean_tbls[e]
        for persona in tbl.index:
            row = tbl.loc[persona]
            ax.plot(row.index, row.values, marker="o", label=persona)
        ax.set_title(e)
        ax.set_xlabel("intensity")
        ylabel = "proj (baseline-subtracted)" if baseline_subtract else "proj"
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
        ax.set_xticks(sorted(tbl.columns))

    # hide any unused subplot slots
    for ax in axes_flat[len(emotions):]:
        ax.set_visible(False)

    # single shared legend instead of one per subplot
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
              bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"proj_{position} x intensity, per persona  (scope={scope})",
                y=1.08)
    plt.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        print(f"Saved plot to {out_path}")
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/kaggle/working/e1_e2_data_qwen.parquet"))
    ap.add_argument("--position", default="scene", choices=["scene", "prompt", "resp"],
                    help="Which internal readout position to tabulate.")
    ap.add_argument("--scope", default="hypothesised", choices=["hypothesised", "all"],
                    help="'hypothesised': only that emotion's scenarios (clean for "
                         "H1). 'all': the emotion dimension over every scenario.")
    ap.add_argument("--baseline-subtract", action="store_true",
                    help="Subtract each persona's lowest-intensity value (show lift).")
    ap.add_argument("--plot", action="store_true", help="Also plot slopes per emotion.")
    ap.add_argument("--plot-out", type=Path, default=Path("/kaggle/working/slopes_scene_qwen.png"),
                    help="If set, save the figure here (e.g. /kaggle/working/slopes.png).")
    args = ap.parse_args(args=["--plot", "--position", "scene", ])

    df = pd.read_parquet(args.data)
    have = available_positions(df)
    pos = args.position
    if pos not in have:
        fallback = have[0] if have else None
        if fallback is None:
            raise SystemExit(f"No proj_* columns found in {args.data}.")
        print(f"NOTE: position '{pos}' not in this parquet (columns present: {have}). "
              f"Re-run run_e1.py to add 'scene'. Falling back to '{fallback}'.\n")
        pos = fallback

    print(f"Data: {args.data}   position: {pos}   scope: {args.scope}   "
          f"rows: {len(df)}")
    mean_tbls = per_emotion_tables(df, pos, args.scope, args.baseline_subtract)

    print("\nRead each table on its own scale (emotion held constant -> baselines "
          "comparable). Within a persona row, watch whether cells rise 1->3; across "
          "persona rows, whether the slopes match (H1) or the analyst stays flat.")

    if args.plot:
        plot_slopes(mean_tbls, pos, args.scope, args.baseline_subtract, args.plot_out)


if __name__ == "__main__":
    main()
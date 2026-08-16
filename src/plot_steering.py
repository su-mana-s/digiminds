from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def compute_zscored_deltas(data: dict):
    """Reproduce the same per-emotion z-scoring the validation script uses,
    across ALL conditions present in the file. Returns:
        emotions: list[str]
        coefs: sorted list of coefs actually present (excludes baseline)
        base_z: {emotion: z}
        by_condition: {(name, coef): {emotion: z}}   (coef=None for baseline)
    """
    emotions = data["meta"]["emotions"]
    conditions = data["conditions"]

    stats = {}
    for e in emotions:
        vals = [c["proj"][e] for c in conditions]
        mu = st.mean(vals)
        sd = st.pstdev(vals) or 1.0
        stats[e] = (mu, sd)

    def z(proj):
        return {e: (proj[e] - stats[e][0]) / stats[e][1] for e in emotions}

    by_condition = {}
    base_z = None
    for c in conditions:
        key = (c["name"], c["coef"])
        by_condition[key] = z(c["proj"])
        if c["coef"] is None:
            base_z = by_condition[key]

    coefs = sorted({c["coef"] for c in conditions if c["coef"] is not None})
    return emotions, coefs, base_z, by_condition


def plot_heatmaps(data: dict, out_path: Path):
    emotions, coefs, base_z, by_condition = compute_zscored_deltas(data)
    steer_names = data["meta"]["steer_target_names"]

    n = len(coefs)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2), squeeze=False)
    axes = axes[0]

    vmax = 0.1
    matrices = {}
    for coef in coefs:
        mat = np.zeros((len(steer_names), len(emotions)))
        for i, name in enumerate(steer_names):
            key = (name, coef)
            if key not in by_condition:
                mat[i, :] = np.nan
                continue
            deltas = {e: by_condition[key][e] - base_z[e] for e in emotions}
            mat[i, :] = [deltas[e] for e in emotions]
        matrices[coef] = mat
        vmax = max(vmax, np.nanmax(np.abs(mat)))

    for ax, coef in zip(axes, coefs):
        mat = matrices[coef]
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(emotions)))
        ax.set_xticklabels(emotions, rotation=45, ha="right")
        ax.set_yticks(range(len(steer_names)))
        ax.set_yticklabels(steer_names)
        ax.set_title(f"coef {coef}")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isnan(mat[i, j]):
                    continue
                # bold the diagonal (own-emotion) cell if this steer target
                # is a real emotion, not a placebo
                is_own = (i < len(emotions) and j == i and steer_names[i] == emotions[i])
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center",
                         fontsize=9, fontweight="bold" if is_own else "normal",
                         color="black")
        # outline the diagonal for the real-emotion rows
        for i, name in enumerate(steer_names):
            if name in emotions:
                j = emotions.index(name)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                            edgecolor="black", linewidth=2))

    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="z-scored delta vs baseline")
    fig.suptitle("STEER (rows) x MEASURE (cols) -- z-scored projection delta - Qwen 2.5 7B IT", y=1.03)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def plot_dose_response(data: dict, out_path: Path):
    emotions, coefs, base_z, by_condition = compute_zscored_deltas(data)

    fig, axes = plt.subplots(1, len(emotions), figsize=(4 * len(emotions), 3.8), squeeze=False)
    axes = axes[0]

    for ax, target in zip(axes, emotions):
        own, best_other, other_name = [], [], []
        used_coefs = []
        for coef in coefs:
            key = (target, coef)
            if key not in by_condition:
                continue
            deltas = {e: by_condition[key][e] - base_z[e] for e in emotions}
            used_coefs.append(coef)
            own.append(deltas[target])
            others = {e: d for e, d in deltas.items() if e != target}
            best_e = max(others, key=others.get)
            best_other.append(others[best_e])
            other_name.append(best_e)

        ax.axhline(0, color="grey", linewidth=0.8)
        ax.plot(used_coefs, own, "o-", color="tab:blue", label=f"own ({target})")
        ax.plot(used_coefs, best_other, "s--", color="tab:red", label="best competitor")
        for x, y, name in zip(used_coefs, best_other, other_name):
            ax.annotate(name, (x, y), fontsize=7, color="tab:red",
                        textcoords="offset points", xytext=(4, -8))
        ax.set_title(target)
        ax.set_xlabel("coef")
        if ax is axes[0]:
            ax.set_ylabel("z-scored delta vs baseline")
        ax.legend(fontsize=8)

    fig.suptitle("Selectivity vs steering strength: own emotion vs strongest competitor", y=1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-path", type=Path, default=Path("/kaggle/working/validation_steer_results_qwen.json"))
    p.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = p.parse_args(args=[])

    data = load_results(args.results_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_heatmaps(data, args.out_dir / "steer_heatmaps.png")
    plot_dose_response(data, args.out_dir / "steer_doseresponse.png")


if __name__ == "__main__":
    main()
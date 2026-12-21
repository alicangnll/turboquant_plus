#!/usr/bin/env python3
"""Generate dense-model KV matrix benchmark charts (Apple M4, 16 GB).

Data source: llama-bench runs on the M4 Mac mini, 2026-12-21, build 31f0635 (46):
  llama-bench -m <model> -r 2 -p 16384 -n 64 -fa on -ctk ... -ctv ...

Models: Bilge-9B-Talimat (qwen3 8B dense, Q4_K_M)
        Inkling-2-Mini-Uncensored (inkling2_loop 26B dense, IQ2_M)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# Palette matching benchmark_m4_16gb_turboquant.png (validator-passed on #0d1117)
BG       = "#0d1117"
PANEL    = "#161b22"
BORDER   = "#30363d"
TEXT     = "#f0f6fc"
MUTED    = "#8b949e"

C_F16    = "#338ced"   # f16 KV baseline
C_TURBOV = "#00a888"   # f16 K + turbo4 V
C_KTURBO = "#e76624"   # turbo4 K + f16 V
C_FULL   = "#d28e05"   # turbo4 K + turbo4 V

# llama-bench medians of 2 reps (both reps agreed to <1%)
DATA = {
    "Bilge-9B (qwen3 8B dense, Q4_K_M)": {
        "pp": {"f16/f16": 136.8, "f16/turbo4": 146.5, "turbo4/f16": 46.5, "turbo4/turbo4": 109.8},
        "tg": {"f16/f16": 19.2,  "f16/turbo4": 17.5,  "turbo4/f16": 15.4, "turbo4/turbo4": 16.4},
    },
    "Inkling-2-Mini (26B dense, IQ2_M)": {
        "pp": {"f16/f16": 95.1,  "f16/turbo4": 93.0,  "turbo4/f16": 94.1, "turbo4/turbo4": 92.2},
        "tg": {"f16/f16": 17.1,  "f16/turbo4": 15.6,  "turbo4/f16": 15.7, "turbo4/turbo4": 14.7},
    },
}

CONFIGS  = ["f16/f16", "f16/turbo4", "turbo4/f16", "turbo4/turbo4"]
COLORS   = [C_F16, C_TURBOV, C_KTURBO, C_FULL]
LABELS_KV = {
    "f16/f16":       "f16 / f16\n(baseline)",
    "f16/turbo4":    "f16 K / turbo4 V\n(recommended)",
    "turbo4/f16":    "turbo4 K / f16 V",
    "turbo4/turbo4": "turbo4 K / turbo4 V\n(hybrid models)",
}


def one_model_chart(ax_pp, ax_tg, name, data, show_ylabel):
    x = np.arange(len(CONFIGS))
    width = 0.62

    pp_vals = [data["pp"][c] for c in CONFIGS]
    tg_vals = [data["tg"][c] for c in CONFIGS]
    pp_base, tg_base = pp_vals[0], tg_vals[0]

    for ax, vals, base, title, unit in (
        (ax_pp, pp_vals, pp_base, f"{name} — Prefill (pp16384, fa on)", "tokens / sec"),
        (ax_tg, tg_vals, tg_base, f"{name} — Decode (tg64, fa on)",     "tokens / sec"),
    ):
        ax.set_facecolor(PANEL)
        bars = ax.bar(x, vals, width, color=COLORS, edgecolor=BG, linewidth=2, zorder=3)
        ax.set_title(title, color=TEXT, fontsize=13, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS_KV[c] for c in CONFIGS], color=TEXT, fontsize=9.5)
        ax.tick_params(axis="y", colors=MUTED, labelsize=9)
        ax.tick_params(axis="x", colors=MUTED)
        ax.set_ylim(0, max(vals) * 1.30)
        ax.grid(axis="y", color=BORDER, linewidth=0.6, alpha=0.55, zorder=0)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if show_ylabel:
            ax.set_ylabel(unit, color=MUTED, fontsize=10)

        for i, (bar, v) in enumerate(zip(bars, vals)):
            pct = (v / base - 1.0) * 100.0
            sign = "+" if pct >= 0 else ""
            pct_txt = "baseline" if i == 0 else f"{sign}{pct:.0f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                f"{v:.1f}", ha="center", va="bottom", color=TEXT, fontsize=10.5, fontweight="bold",
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.115,
                pct_txt, ha="center", va="bottom",
                color=(MUTED if i == 0 else (C_TURBOV if pct >= 0 else "#eb6263")),
                fontsize=8.6, fontweight="bold",
            )


def main():
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 9.2), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.075, wspace=0.24, hspace=0.34)

    names = list(DATA.keys())
    one_model_chart(axes[0][0], axes[0][1], names[0], DATA[names[0]], show_ylabel=True)
    one_model_chart(axes[1][0], axes[1][1], names[1], DATA[names[1]], show_ylabel=True)

    fig.suptitle(
        "Dense-Model KV Matrix (Apple M4 16 GB, 16K ctx, llama-bench, fa on)",
        color=TEXT, fontsize=17, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.905,
        "turbo4 V keeps prefill at (Bilge: above) f16 speed and saves ~50% KV memory  ·  "
        "turbo4 K hurts dense prefill  ·  decode is weight-bandwidth-bound everywhere",
        ha="center", color=MUTED, fontsize=10.5,
    )
    fig.text(
        0.5, 0.018,
        "llama-bench medians of 2 runs, build 31f0635  ·  -p 16384 -n 64 -fa on  ·  "
        "M4 Mac mini, macOS, Metal, 4 threads  ·  measured 2026-12-21",
        ha="center", color=MUTED, fontsize=9,
    )

    out = OUT_DIR / "benchmark_dense_kv_matrix_m4.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

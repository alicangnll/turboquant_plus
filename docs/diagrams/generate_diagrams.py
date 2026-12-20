#!/usr/bin/env python3
"""Generate clean, dark-themed architecture diagrams for TurboQuant+ and LLMTuning."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent

# Palette matching benchmark_m4_16gb_turboquant.png
BG       = "#0d1117"
PANEL    = "#161b22"
CARD     = "#1c2331"
CARD_ALT = "#19202c"
BORDER   = "#30363d"
TEXT     = "#f0f6fc"
MUTED    = "#8b949e"
BLUE     = "#58a6ff"
TEAL     = "#2dd4bf"
PURPLE   = "#a855f7"
AMBER    = "#f59e0b"
GREEN    = "#22c55e"
RED      = "#ef4444"


def box(ax, x, y, w, h, title=None, lines=None, accent=BLUE, fill=CARD,
        title_size=11.0, body_size=8.8, badge=None, radius=0.014, lw=1.6):
    # Main card
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fill, edgecolor=accent, linewidth=lw, zorder=3
    )
    ax.add_patch(p)
    # Top accent bar inside card
    bar_h = min(0.010, h * 0.10)
    bar = FancyBboxPatch(
        (x + 0.003, y + h - bar_h - 0.002), w - 0.006, bar_h,
        boxstyle=f"round,pad=0.0,rounding_size={radius * 0.4}",
        facecolor=accent, edgecolor="none", alpha=0.88, zorder=4
    )
    ax.add_patch(bar)

    top_y = y + h - bar_h - 0.018
    if badge:
        ax.text(
            x + w - 0.012, top_y + 0.002, badge,
            ha="right", va="top", fontsize=7.6, fontweight="bold",
            color=BG, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=accent, edgecolor="none"),
            zorder=5
        )
    if title:
        ax.text(
            x + 0.014, top_y, title,
            ha="left", va="top", fontsize=title_size, fontweight="bold",
            color=TEXT, family="DejaVu Sans", zorder=5
        )
        body_y = top_y - 0.032
    else:
        body_y = y + h - 0.022

    if lines:
        avail_h = max(body_y - (y + 0.014), 0.04)
        default_step = 0.0245 if body_size >= 8.5 else 0.0215
        line_step = min(default_step, avail_h / max(len(lines), 1))
        for i, item in enumerate(lines):
            if isinstance(item, tuple):
                txt, col, mono = item
            else:
                txt, col, mono = item, MUTED, False
            if txt == "---":
                ly = body_y - i * line_step - line_step * 0.35
                ax.plot([x + 0.014, x + w - 0.014], [ly, ly], color=BORDER, lw=0.9, zorder=5)
                continue
            ax.text(
                x + 0.014, body_y - i * line_step, txt,
                ha="left", va="top", fontsize=body_size,
                color=col,
                family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                zorder=5
            )


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.8, rad=0.0, label=None, lx=None, ly=None, label_color=None):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=6
    )
    ax.add_patch(a)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx, ty, label, ha="center", va="center",
            fontsize=8.0, fontweight="bold",
            color=label_color or color, family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=color, lw=0.8),
            zorder=7
        )


def make_turboquant_diagram():
    fig = plt.figure(figsize=(18, 10.2), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.968, "TurboQuant+ KV Cache Compression Algorithm (PolarQuant + WHT)",
            ha="center", va="top", fontsize=19, fontweight="bold", color=TEXT, family="DejaVu Sans")
    ax.text(0.5, 0.930, "v1.2.0-b13494  ·  Asymmetric K/V Quantization (turbo4 / turbo3 / turbo2)  ·  Metal · CUDA · Vulkan · CPU",
            ha="center", va="top", fontsize=10.8, color=MUTED, family="DejaVu Sans")

    # Subtle stage background strips (leave top channel 0.855..0.905 for Q bypass & bottom channel 0.165..0.195 for QSA)
    stages = [
        (0.020, 0.215, "1. INPUT & PROTECTION", BLUE),
        (0.255, 0.240, "2. WRITE PATH (COMPRESS)", PURPLE),
        (0.515, 0.205, "3. KV STORAGE (GPU RAM)", TEAL),
        (0.740, 0.240, "4. READ PATH (FLASH ATTN)", GREEN),
    ]
    for sx, sw, slabel, scol in stages:
        bg_panel = FancyBboxPatch(
            (sx, 0.200), sw, 0.650,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            facecolor=PANEL, edgecolor=BORDER, linewidth=1.1, zorder=1
        )
        ax.add_patch(bg_panel)
        ax.text(sx + sw / 2, 0.836, slabel, ha="center", va="top",
                fontsize=9.2, fontweight="bold", color=scol, family="DejaVu Sans", zorder=2)

    # --- STAGE 1: Inputs ---
    box(ax, 0.032, 0.625, 0.191, 0.180,
        title="Query Tensor (Q)",
        badge="Natural",
        accent=BLUE,
        body_size=8.3,
        lines=[
            ("Shape: [n_head, head_dim]", TEXT, True),
            ("FP16 / FP32 natural domain", MUTED, False),
            ("llama-graph.cpp matches K:", TEXT, False),
            ("  K=turbo4 -> Q unchanged", TEAL, True),
            ("  K=turbo2/3 -> WHT(Q)", PURPLE, True),
        ])

    box(ax, 0.032, 0.415, 0.191, 0.185,
        title="Key & Value (K, V)",
        badge="FP16/FP32",
        accent=AMBER,
        body_size=8.3,
        lines=[
            ("Raw transformer activations", TEXT, False),
            ("are heavy-tailed & spiky;", MUTED, False),
            ("outliers ruin naive 2–4 bit.", MUTED, False),
            ("Routed by --cache-type-k/v", AMBER, True),
            ("into turbo4 / turbo3 / turbo2", AMBER, True),
        ])

    box(ax, 0.032, 0.215, 0.191, 0.176,
        title="QSA Sparse Indexer",
        badge="Qwen4",
        accent=RED,
        body_size=8.3,
        lines=[
            ("llama-memory-hybrid-idx.cpp", TEXT, True),
            ("Keeps indexer KV unrotated", MUTED, False),
            ("in q8_0 (~5.3 KB/tok) to", TEXT, False),
            ("protect top-K block selection", MUTED, False),
            ("-> 100% needle recall @ 128K", GREEN, True),
        ])

    # --- STAGE 2: Write Path ---
    box(ax, 0.268, 0.545, 0.214, 0.260,
        title="turbo4 Path (Default K)",
        badge="3.76×",
        accent=TEAL,
        body_size=8.4,
        lines=[
            ("1. WHT Skipped (Natural)", TEAL, True),
            ("   Stored directly in natural", MUTED, False),
            ("   coordinate space.", MUTED, False),
            ("2. PolarQuant 4-bit Pack", TEXT, True),
            ("   block_turbo4_0: 68 B / 128", TEXT, True),
            ("   4.25 bits/val (norm + 4b)", MUTED, False),
            ("3. GPU Write Kernel", BLUE, True),
            ("   set_rows_turbo4", MUTED, True),
            ("   (Metal / CUDA / Vulkan / CPU)", MUTED, True),
        ])

    box(ax, 0.268, 0.215, 0.214, 0.305,
        title="turbo3 / turbo2 (Default V)",
        badge="4.6–6.4×",
        accent=PURPLE,
        body_size=8.3,
        lines=[
            ("1. Fast WHT Rotation", PURPLE, True),
            ("   X_rot = H · X  (O(d log d))", TEXT, True),
            ("   Fixed random sign seed;", MUTED, False),
            ("   rotates spikes into near-", MUTED, False),
            ("   Gaussian (Beta) distribution.", MUTED, False),
            ("2. PolarQuant Centroids", TEXT, True),
            ("   turbo3: 14 B / 32 (3.5 b/v)", TEAL, True),
            ("   turbo2: 10 B / 32 (2.5 b/v)", AMBER, True),
            ("3. GPU Write Kernel", BLUE, True),
            ("   set_rows_turbo3 / turbo2", MUTED, True),
            ("   stored in WHT-rotated space", MUTED, False),
        ])

    # --- STAGE 3: Compressed KV Cache ---
    box(ax, 0.528, 0.490, 0.179, 0.315,
        title="Compressed KV",
        badge="In RAM",
        accent=TEAL,
        body_size=8.3,
        lines=[
            ("Stays resident in GPU", TEXT, False),
            ("VRAM / Unified Memory!", TEAL, False),
            ("Zero SSD streaming on", GREEN, False),
            ("decode steps.", GREEN, False),
            ("---", BORDER, False),
            ("Qwen4-35B-A3B layout:", TEXT, False),
            ("10 full-attn + 31 SSM", MUTED, True),
            ("K(t4)+V(t3): 4.84 KB/t", TEAL, True),
            ("w/ QSA idx: 10.16 KB/t", AMBER, True),
            ("160K ctx:    ~1.6 GB KV", GREEN, True),
            ("1M ctx:     ~10.0 GB KV", BLUE, True),
        ])

    box(ax, 0.528, 0.215, 0.179, 0.250,
        title="Compression vs FP16",
        badge="Bits/Val",
        accent=BLUE,
        body_size=8.3,
        lines=[
            ("FP16   16.00 b  (1.00×)", MUTED, True),
            ("Q8_0    8.50 b  (1.88×)", MUTED, True),
            ("turbo4  4.25 b  (3.76×)", TEAL, True),
            ("turbo3  3.50 b  (4.57×)", PURPLE, True),
            ("turbo2  2.50 b  (6.40×)", AMBER, True),
            ("---", BORDER, False),
            ("Recommended default:", TEXT, False),
            ("-ctk turbo4 -ctv turbo3", GREEN, True),
        ])

    # --- STAGE 4: Flash Attention Read Path ---
    box(ax, 0.753, 0.535, 0.214, 0.270,
        title="Domain-Matched Q·K^T",
        badge="In-Kernel",
        accent=GREEN,
        body_size=8.4,
        lines=[
            ("llama-graph.cpp checks K:", TEXT, False),
            ("• K = turbo4 (natural):", TEAL, True),
            ("  Q stays natural -> Q·K^T", MUTED, True),
            ("• K = turbo2/3 (rotated):", PURPLE, True),
            ("  GGML_OP_TURBO_WHT(Q) ->", MUTED, True),
            ("  Q_rot · K_rot^T  (exact!)", MUTED, True),
            ("Fused dequant LUT inside", TEXT, False),
            ("Flash Attention kernels:", TEXT, False),
            ("Metal · CUDA · Vulkan · CPU", GREEN, True),
        ])

    box(ax, 0.753, 0.215, 0.214, 0.295,
        title="Softmax · V & Inv-WHT",
        badge="Output",
        accent=BLUE,
        body_size=8.3,
        lines=[
            ("1. Attention Weights", TEXT, True),
            ("   P = softmax(Q·K^T / √d)", MUTED, True),
            ("2. Fused V Dequant", TEXT, True),
            ("   O_dom = P · dequant(V)", MUTED, True),
            ("   (in V's storage domain)", MUTED, False),
            ("3. Conditional Inv-WHT", PURPLE, True),
            ("   V = turbo2/3 -> H^-1·O", PURPLE, True),
            ("   V = turbo4   -> no-op", TEAL, True),
            ("4. Final Attention Out", GREEN, True),
            ("   O_natural -> next layer", GREEN, True),
        ])

    # Arrows connecting stages
    arrow(ax, 0.225, 0.545, 0.265, 0.675, color=TEAL, rad=-0.08, label="K (t4)", lx=0.245, ly=0.630)
    arrow(ax, 0.225, 0.460, 0.265, 0.375, color=PURPLE, rad=0.08, label="V (t3/2)", lx=0.245, ly=0.405)
    arrow(ax, 0.484, 0.675, 0.525, 0.675, color=TEAL)
    arrow(ax, 0.484, 0.380, 0.525, 0.560, color=PURPLE, rad=-0.10)
    arrow(ax, 0.709, 0.675, 0.750, 0.675, color=GREEN, label="K", lx=0.730, ly=0.700)
    arrow(ax, 0.709, 0.550, 0.750, 0.380, color=BLUE, rad=0.10, label="V", lx=0.730, ly=0.465)
    arrow(ax, 0.860, 0.532, 0.860, 0.514, color=GREEN)

    # Clean orthogonal top rail for Q bypass (routed clear of stage headers!)
    rail_y = 0.880
    ax.plot([0.212, 0.212, 0.765], [0.810, rail_y, rail_y], color=BLUE, lw=1.9, zorder=6)
    arrow(ax, 0.765, rail_y, 0.765, 0.812, color=BLUE, lw=1.9)
    ax.text(0.490, rail_y, "Q Bypass  (llama-graph.cpp applies WHT(Q) only when K is turbo2/3)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=BLUE,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=BLUE, lw=0.9), zorder=7)

    # Clean orthogonal bottom rail for QSA Indexer -> Flash Attention (never touches boxes!)
    qsa_y = 0.178
    ax.plot([0.128, 0.128, 0.860], [0.212, qsa_y, qsa_y], color=RED, lw=1.6, ls="-", zorder=6)
    arrow(ax, 0.860, qsa_y, 0.860, 0.212, color=RED, lw=1.6)
    ax.text(0.495, qsa_y, "QSA Sparse Indexer (unrotated q8_0)  ->  Top-K Block Selection in Flash Attention",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=RED,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=RED, lw=0.8), zorder=7)

    # Bottom summary banner
    banner = FancyBboxPatch(
        (0.020, 0.024), 0.960, 0.126,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=PANEL, edgecolor=BORDER, linewidth=1.2, zorder=2
    )
    ax.add_patch(banner)
    ax.text(0.036, 0.132, "LIVE VERIFIED ON APPLE M4 16 GB (Qwen4-35B-A3B UD-IQ2_XXS, turbo4/turbo3, --no-turbo-async)",
            ha="left", va="top", fontsize=9.8, fontweight="bold", color=TEAL, family="DejaVu Sans", zorder=3)
    stats = [
        ("160K Context + Heretic-v3 LoRA:", "12.75 GB RSS · 0 swap · 38.9 tok/s @ 128K filled · 100% exact needle recall (126,637 tok)", TEXT),
        ("196K Context (Base):", "12.53 GB RSS · 0 swap · 264.2 tok/s prefill · 33.8–39.7 tok/s decode · 100% needle recall", TEXT),
        ("Orthogonality Proof:", "Because H^T H = I, (H·Q)^T (H·K) = Q^T K exactly — zero rotation error before quantization.", MUTED),
    ]
    for i, (k, v, c) in enumerate(stats):
        yy = 0.100 - i * 0.026
        ax.text(0.036, yy, k, ha="left", va="top", fontsize=8.8, fontweight="bold", color=BLUE, family="DejaVu Sans", zorder=3)
        ax.text(0.265, yy, v, ha="left", va="top", fontsize=8.8, color=c, family="DejaVu Sans", zorder=3)

    out = OUT_DIR / "turboquant_algorithm.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def make_llmtuning_diagram():
    fig = plt.figure(figsize=(18, 10.6), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.965, "LLMTuning — 3-Stage Async Weight Paging & Memory Hierarchy",
            ha="center", va="top", fontsize=19, fontweight="bold", color=TEXT, family="DejaVu Sans")
    ax.text(0.5, 0.926, "v1.2.0-b13494  ·  OS-Level Weight Virtualization (madvise + TQR)  ·  Dense + MoE/SSM Experts  ·  Apple M4 Measured",
            ha="center", va="top", fontsize=10.8, color=MUTED, family="DejaVu Sans")

    # --- ROW 1: 3-Stage Pipeline ---
    row1_panel = FancyBboxPatch(
        (0.020, 0.610), 0.960, 0.285,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=PANEL, edgecolor=BORDER, linewidth=1.1, zorder=1
    )
    ax.add_patch(row1_panel)
    ax.text(0.035, 0.880, "A. THREE-STAGE WEIGHT VIRTUALIZATION PIPELINE (llama-llmtuning.cpp)",
            ha="left", va="top", fontsize=9.6, fontweight="bold", color=BLUE, family="DejaVu Sans", zorder=2)

    box(ax, 0.032, 0.628, 0.212, 0.226,
        title="Stage 1: Cold Boot Evict",
        badge="Boot",
        accent=BLUE,
        lines=[
            ("1. mmap(GGUF or .tqr)", TEXT, True),
            ("   TQR page-aligned cache", MUTED, False),
            ("   eliminates repack buffer.", MUTED, False),
            ("2. MADV_DONTNEED all layers", BLUE, True),
            ("   Covers dense + MoE/SSM:", MUTED, False),
            ("   ffn_*_exps, ssm_in/out", TEAL, True),
            ("-> Boot RSS ~1.1–1.9 GB", GREEN, True),
        ])

    box(ax, 0.272, 0.628, 0.220, 0.226,
        title="Stage 2: Async Prefetch",
        badge="2 Threads",
        accent=PURPLE,
        lines=[
            ("Ring queue: LOOKAHEAD = 2", TEXT, True),
            ("While computing layer N:", MUTED, False),
            ("• Enqueue N+1 and N+2", PURPLE, True),
            ("• MADV_WILLNEED (macOS)", MUTED, True),
            ("• + posix_fadvise (Linux)", MUTED, True),
            ("Memory pressure guard:", AMBER, False),
            ("drops N+2 if free RAM low", MUTED, False),
        ])

    box(ax, 0.520, 0.628, 0.212, 0.226,
        title="Stage 3: Active Eviction",
        badge="Post-N",
        accent=AMBER,
        lines=[
            ("Immediately after layer N:", TEXT, False),
            ("• macOS: MADV_DONTNEED", AMBER, True),
            ("  instant physical release", MUTED, False),
            ("• Linux: MADV_FREE", TEAL, True),
            ("  lazy reclaim under load", MUTED, False),
            ("Skips GPU-only buffers", MUTED, False),
            ("-> Only 2–3 layers in RAM", GREEN, True),
        ])

    box(ax, 0.760, 0.628, 0.208, 0.226,
        title="Stage 4: Async KV Thread",
        badge="Thread 3",
        accent=TEAL,
        lines=[
            ("llama_kv_compress_worker:", TEXT, True),
            ("Compresses f16 KV buffers", MUTED, False),
            ("in-place asynchronously:", MUTED, False),
            ("• K -> TURBO4_0", TEAL, True),
            ("• V -> TURBO3_0", PURPLE, True),
            ("Overlaps with layer N+1", MUTED, False),
            ("Auto-skipped if GPU-only", GREEN, True),
        ])

    arrow(ax, 0.246, 0.742, 0.269, 0.742, color=PURPLE)
    arrow(ax, 0.494, 0.742, 0.517, 0.742, color=AMBER)
    arrow(ax, 0.734, 0.742, 0.757, 0.742, color=TEAL)

    # --- ROW 2: Concurrency Gantt Timeline ---
    row2_panel = FancyBboxPatch(
        (0.020, 0.340), 0.960, 0.245,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=PANEL, edgecolor=BORDER, linewidth=1.1, zorder=1
    )
    ax.add_patch(row2_panel)
    ax.text(0.035, 0.570, "B. CONCURRENCY TIMELINE — COMPUTE & SSD I/O OVERLAP (1 DECODE STEP)",
            ha="left", va="top", fontsize=9.6, fontweight="bold", color=TEAL, family="DejaVu Sans", zorder=2)

    # Lane headers
    lanes = [
        (0.500, "Thread 0 · Compute", BLUE),
        (0.450, "Threads 1–2 · Prefetch", PURPLE),
        (0.400, "Evict · madvise", AMBER),
        (0.354, "Thread 3 · KV Compress", TEAL),
    ]
    for ly, ltxt, lcol in lanes:
        ax.text(0.035, ly + 0.017, ltxt, ha="left", va="center",
                fontsize=8.8, fontweight="bold", color=lcol, family="DejaVu Sans", zorder=3)
        ax.plot([0.195, 0.965], [ly + 0.017, ly + 0.017], color=BORDER, lw=0.8, ls="--", zorder=2)

    def gantt_block(x, y, w, h, label, col):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=col, edgecolor=BG, linewidth=1.2, alpha=0.88, zorder=4
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=BG, family="DejaVu Sans Mono", zorder=5)

    # Time columns T0..T4
    cols = [0.205, 0.360, 0.515, 0.670, 0.825]
    bw = 0.138
    bh = 0.034
    for idx, cx in enumerate(cols):
        ax.text(cx + bw / 2, 0.544, f"Step t+{idx}", ha="center", va="bottom",
                fontsize=8.0, color=MUTED, family="DejaVu Sans Mono", zorder=3)
        # Compute lane
        gantt_block(cx, 0.500, bw, bh, f"Compute L{idx}", BLUE)
        # Prefetch lane (N+1, N+2)
        gantt_block(cx, 0.450, bw * 0.48, bh, f"L{idx+1}", PURPLE)
        gantt_block(cx + bw * 0.51, 0.450, bw * 0.48, bh, f"L{idx+2}", "#8b5cf6")
        # Evict lane (N-1)
        if idx == 0:
            gantt_block(cx, 0.400, bw, bh, "Cold Evict", RED)
        else:
            gantt_block(cx, 0.400, bw * 0.62, bh, f"Free L{idx-1}", AMBER)
        # KV compress lane
        if idx > 0:
            gantt_block(cx + bw * 0.12, 0.354, bw * 0.78, bh, f"KV(L{idx-1})->t4/3", TEAL)

    # --- ROW 3: Two Execution Modes + Measured M4 NVMe vs Unified Memory ---
    box(ax, 0.020, 0.032, 0.470, 0.285,
        title="Mode 1: RAM-Resident GPU (--no-turbo-async · Default in qwen4-mac)",
        badge="120 GB/s RAM",
        accent=GREEN,
        fill=PANEL,
        title_size=10.2,
        body_size=8.6,
        lines=[
            ("When model + compressed KV fit in Unified Memory / VRAM (-ngl 99):", TEXT, False),
            ("• Every decode step runs strictly at Unified Memory speed (~120 GB/s M4).", GREEN, False),
            ("• Measured Qwen4-35B-A3B (16 GB M4, 160K–196K ctx, turbo4/turbo3):", TEXT, False),
            ("  38.9–39.7 tok/s decode · 216–264 tok/s prefill · 12.5–12.7 GB RSS", TEAL, True),
            ("• Cold NVMe SSD (measured 2.13–2.35 GB/s, F_NOCACHE) is NOT streamed", MUTED, False),
            ("  per decode token — used only for one-time cold KV/prefix restore:", MUTED, False),
            ("  1K-tok KV block (5–10 MB): ~2.4–4.8 ms SSD vs ~3,790 ms re-prefill", AMBER, True),
            ("  (4 KB Engram page fault: 0.109 ms cold -> 0 ms once warm in page cache)", MUTED, True),
        ])

    box(ax, 0.510, 0.032, 0.470, 0.285,
        title="Mode 2: Weight Virtualization (--turbo-async · Models > RAM)",
        badge="2.3 GB/s SSD",
        accent=AMBER,
        fill=PANEL,
        title_size=10.2,
        body_size=8.6,
        lines=[
            ("When weights exceed RAM (e.g. 70B on 16–24 GB, or CPU offload -ngl 0):", TEXT, False),
            ("• 3-stage madvise + TQR streams only active layers through ~1–3 GB RAM.", AMBER, False),
            ("• Measured Qwen4-35B-A3B (22 GB on disk, -ngl 0, --turbo-async, M4):", TEXT, False),
            ("  1.93 GB peak RAM · 0 swap · 25.6 tok/s prefill · 16.2 tok/s decode", GREEN, True),
            ("• Auto-skip safety (llama-context.cpp): if all layer weights are GPU-", MUTED, False),
            ("  resident (-ngl 99), CPU async pipeline auto-skips with 0% overhead.", MUTED, False),
            ("• True cold NVMe block latency (Apple M4 256 GB, F_NOCACHE):", TEXT, False),
            ("  64 KB: 0.13 ms | 256 KB: 0.26 ms | 1 MB: 0.74 ms | 4 MB: 2.05 ms", BLUE, True),
        ])

    out = OUT_DIR / "llmtuning_pipeline.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_turboquant_diagram()
    make_llmtuning_diagram()

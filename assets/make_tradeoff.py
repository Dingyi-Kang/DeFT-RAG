"""Draws assets/tradeoff_light.png (the dark theme is kept but not drawn): average accuracy against mean time per question for every method of the
README's v2 table (1,000 questions per benchmark; average over MuSiQue, 2WikiMultiHopQA and HotpotQA).
usage: python assets/make_tradeoff.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# name: (MuSiQue acc, s), (2Wiki acc, s), (HotpotQA acc, s), family  -- the README table
M = {
    "No retrieval": ((0.207, 7.76), (0.412, 2.69), (0.418, 4.03), "std"),
    "Vanilla RAG": ((0.392, 7.94), (0.677, 5.64), (0.799, 2.68), "std"),
    "RAG + rerank": ((0.416, 8.44), (0.674, 5.46), (0.826, 2.82), "std"),
    "IRCoT": ((0.476, 18.49), (0.798, 9.02), (0.822, 6.93), "iter"),
    "Self-Ask": ((0.559, 15.76), (0.825, 4.62), (0.809, 8.79), "iter"),
    "LogicRAG": ((0.490, 9.94), (0.851, 6.32), (0.802, 4.10), "iter"),
    "Hi-Q": ((0.557, 23.75), (0.790, 10.99), (0.841, 7.68), "iter"),
    "G3RAG": ((0.506, 13.02), (0.730, 4.87), (0.819, 3.80), "graph"),
    "LinearRAG": ((0.441, 10.33), (0.833, 5.35), (0.825, 4.86), "graph"),
    "HippoRAG 2": ((0.438, 9.24), (0.735, 5.12), (0.786, 3.97), "graph"),
    "HippoRAG": ((0.242, 5.84), (0.664, 4.61), (0.601, 3.19), "graph"),
    "LightRAG": ((0.431, 8.42), (0.666, 6.47), (0.796, 6.90), "graph"),
    "PathRAG": ((0.403, 7.80), (0.638, 3.75), (0.775, 4.23), "graph"),
    "MemGraphRAG": ((0.384, 8.81), (0.645, 4.49), (0.753, 3.33), "graph"),
    "DeFT-RAG v2 (ours)": ((0.635, 2.96), (0.864, 2.45), (0.858, 1.19), "ours"),
}
# label placement (dx, dy in points; ha) chosen so that no two labels overlap
LAB = {"No retrieval": (8, 0, "left"), "Vanilla RAG": (-8, -2, "right"), "RAG + rerank": (-8, 6, "right"),
       "IRCoT": (0, -14, "center"), "Self-Ask": (0, 9, "center"), "LogicRAG": (-6, 8, "right"),
       "Hi-Q": (0, 9, "center"), "G3RAG": (8, -3, "left"), "LinearRAG": (8, 1, "left"),
       "HippoRAG 2": (8, 3, "left"), "HippoRAG": (8, 0, "left"), "LightRAG": (8, -6, "left"),
       "PathRAG": (-8, -6, "right"), "MemGraphRAG": (8, -7, "left"), "DeFT-RAG v2 (ours)": (13, -2, "left")}
THEME = {
    "light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", ours="#eb6834", iter="#2a78d6",
                  graph="#1baf7a", std="#8a8984"),
    "dark": dict(bg="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", ours="#d95926", iter="#3987e5",
                 graph="#199e70", std="#8f8e88"),
}
NAMES = {"ours": "DeFT-RAG v2 (ours)", "iter": "Iterative RAG", "graph": "Graph-based RAG", "std": "Standard RAG / no retrieval"}


def draw(mode):
    t = THEME[mode]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=200)
    fig.patch.set_facecolor(t["bg"]); ax.set_facecolor(t["bg"])
    for fam in ("std", "graph", "iter", "ours"):
        pts = [(n, sum(v[i][1] for i in range(3)) / 3, sum(v[i][0] for i in range(3)) / 3) for n, v in M.items() if v[3] == fam]
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        big = fam == "ours"
        ax.scatter(xs, ys, s=420 if big else 64, color=t[fam], edgecolors=t["bg"], linewidths=2, zorder=4 if big else 3,
                   marker="*" if big else "o", label=NAMES[fam])
        for n, x, y in pts:
            dx, dy, ha = LAB[n]
            ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=11 if big else 9.5, fontweight="bold" if big else "normal",
                        color=t["ink"] if big else t["ink2"], zorder=5)
    # the direction of "better": more accurate (up) and faster (left)
    ax.annotate("", xy=(1.3, 0.56), xytext=(3.4, 0.44), arrowprops=dict(arrowstyle="-|>", color=t["ink2"], lw=1.3))
    ax.text(2.55, 0.515, "better", color=t["ink2"], fontsize=10, ha="left", va="bottom", rotation=0, style="italic")
    ax.set_xlim(0, 15.5); ax.set_ylim(0.32, 0.83)
    ax.set_xlabel("Mean time per question (seconds)  ← faster", color=t["ink"])
    ax.set_ylabel("Accuracy (LLM-judged)  → more accurate", color=t["ink"])
    ax.set_title("Accuracy vs. time per question, average of MuSiQue, 2WikiMultiHopQA and HotpotQA",
                 color=t["ink"], fontsize=11.5, loc="left", pad=10)
    ax.grid(True, color=t["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], length=0)
    h, l = ax.get_legend_handles_labels(); order = [3, 2, 1, 0]
    lg = ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower right", frameon=False, fontsize=9.5,
                   labelcolor=t["ink2"], scatterpoints=1, markerscale=0.9)
    fig.text(0.01, 0.005, "1,000 questions per benchmark; Qwen3.6-35B-A3B (4-bit) backbone; judged by Qwen3.8-27B.",
             color=t["ink2"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tradeoff_{mode}.png")
    fig.savefig(out, facecolor=t["bg"]); plt.close(fig); print(out)


for m in ("light",):          # one chart for every reader (white background)
    draw(m)

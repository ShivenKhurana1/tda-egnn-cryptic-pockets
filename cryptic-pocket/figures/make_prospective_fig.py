"""Figure: Phase 313 prospective validation (cryptic sites first seen in holo structures released after CryptoBench was built)."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H = Path(__file__).resolve().parent; P = H.parent / "phase313"
S = json.load(open(P / "phase313_summary.json")); M = {m["key"]: m for m in json.load(open(P / "phase313b_manifest.json"))}
C312 = json.load(open(H.parent / "phase312" / "phase312_summary.json"))["cryptic16_rows"]
INK, INK2, GRID, SURF, GRAY = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb", "#b4b2aa"
OURS, P2R = "#2a78d6", "#1baf7a"
ADD = {"PEG", "PGE", "PG4", "1PE", "P6G", "MES", "EDO", "GOL", "SO4", "PO4", "ACT", "DMS", "TRS", "EPE", "FMT", "CL", "NA", "IMD", "MPD", "BME"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

rows = sorted(S["rows"], key=lambda r: r["auc"])
add = [set(M[r["key"]]["ligands"]) <= ADD for r in rows]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.4), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.6})

# A: every prospective protein, ours vs P2Rank on the same apo structure
for y, (r, a) in enumerate(zip(rows, add)):
    ax1.plot([r["p2rank"], r["auc"]], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
    ax1.scatter(r["p2rank"], y, s=46, color=P2R, edgecolor=SURF, lw=1.2, zorder=2)
    ax1.scatter(r["auc"], y, s=54, color=SURF if a else OURS, edgecolor=OURS, lw=1.8 if a else 1.2, zorder=3)
ax1.set_yticks(range(len(rows)))
ax1.set_yticklabels([f"{r['key'].split('_')[0]} {r['key'].split('_')[1]}" for r in rows], fontsize=8.5, family="DejaVu Sans Mono")
for t, a in zip(ax1.get_yticklabels(), add): t.set_color(GRAY if a else INK2)
ax1.axvline(0.5, ls=(0, (3, 3)), color=GRAY, lw=1, zorder=0); ax1.text(0.5, len(rows) - 0.2, "chance", ha="center", fontsize=8, color=INK2)
ax1.set_xlim(0, 1.02); ax1.set_ylim(-0.7, len(rows) + 0.3); ax1.set_xlabel("ROC-AUC on the cryptic site")
ax1.xaxis.grid(True, color=GRID, lw=0.8); ax1.set_axisbelow(True)
for s in ("top", "right", "left"): ax1.spines[s].set_visible(False)
ax1.tick_params(axis="y", length=0)
w = S["prospective"]["wins"]
ax1.set_title(f"A   Each prospective protein (n = {len(rows)})\n     this model higher on {w}/{len(rows)}", loc="left", color=INK, fontsize=11)
ax1.legend(handles=[Line2D([], [], marker="o", ls="", color=OURS, markeredgecolor=SURF, ms=7.5, label="TDA-EGNN (this work)"),
                    Line2D([], [], marker="o", ls="", color=P2R, markeredgecolor=SURF, ms=7, label="P2Rank 2.5.1"),
                    Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=OURS, markeredgewidth=1.8, ms=7.5,
                           label="site defined only by an additive (PEG, MES, imidazole; gray label)")],
           frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", bbox_to_anchor=(-0.02, -0.085), ncol=3, handletextpad=0.4, columnspacing=1.6)

# B: mean per-protein AUC with 95% protein bootstrap intervals
by = lambda f: [r for r in S["rows"] if f(r)]
groups = [("CryptoBench strictly cryptic\ntest proteins (reference)", [r["apo"] for r in C312], None, "16"),
          ("Prospective, all\n(pre-registered primary)", [r["auc"] for r in S["rows"]], [r["p2rank"] for r in S["rows"]], "22"),
          ("Prospective, protein family\nabsent from CryptoBench", [r["auc"] for r in by(lambda r: not r["cb_any"])],
           [r["p2rank"] for r in by(lambda r: not r["cb_any"])], "12"),
          ("Drug-like ligand sites\n(post hoc)", [r["auc"] for r in by(lambda r: not set(M[r["key"]]["ligands"]) <= ADD)],
           [r["p2rank"] for r in by(lambda r: not set(M[r["key"]]["ligands"]) <= ADD)], "14"),
          ("Additive-only sites\n(post hoc)", [r["auc"] for r in by(lambda r: set(M[r["key"]]["ligands"]) <= ADD)],
           [r["p2rank"] for r in by(lambda r: set(M[r["key"]]["ligands"]) <= ADD)], "8")]
ytk, ylab = [], []
for g, (name, a, b, n) in enumerate(groups):
    y0 = len(groups) - 1 - g
    if g == 3: ax2.axhline(y0 + 0.62, color=GRID, lw=1)
    for v, col, dy in ((a, OURS, 0.15 if b else 0), (b, P2R, -0.15)):
        if v is None: continue
        m, lo, hi = ci(v); y = y0 + dy
        ax2.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", alpha=0.55 if g == 0 else 1)
        ax2.scatter(m, y, s=58, color=col, edgecolor=SURF, lw=1.2, zorder=3, alpha=0.55 if g == 0 else 1)
        ax2.text(hi + 0.012, y, f"{m:.3f}", va="center", fontsize=9, color=INK, fontweight="bold" if col == OURS else "normal")
    if b is not None:
        d = np.asarray(a) - np.asarray(b); dm, dlo, dhi = ci(d)
        ax2.text(1.0, y0, f"{dm:+.3f}\n[{dlo:+.2f}, {dhi:+.2f}]", va="center", ha="right", fontsize=8.5, color=INK2, linespacing=1.15)
    ytk.append(y0); ylab.append(f"{name}  n={n}")
ax2.text(1.0, len(groups) - 0.45, "difference\n[95% CI]", ha="right", va="bottom", fontsize=8.5, color=INK2, linespacing=1.15)
ax2.set_yticks(ytk); ax2.set_yticklabels(ylab, fontsize=8.8)
ax2.axvline(0.5, ls=(0, (3, 3)), color=GRAY, lw=1, zorder=0)
ax2.set_xlim(0.4, 1.0); ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8]); ax2.set_ylim(-0.6, len(groups) - 0.1)
ax2.set_xlabel("Mean per-protein ROC-AUC (95% protein bootstrap interval)")
ax2.xaxis.grid(True, color=GRID, lw=0.8); ax2.set_axisbelow(True)
for s in ("top", "right", "left"): ax2.spines[s].set_visible(False)
ax2.tick_params(axis="y", length=0)
pr = S["prospective"]
ax2.set_title(f"B   Accuracy on later-discovered sites matches the benchmark\n     top-10 residues hit the site in {pr['hit10']:.0%} of proteins "
              f"(P2Rank {pr['p2rank_hit10']:.0%})", loc="left", color=INK, fontsize=11)
fig.text(0.5, -0.06, "Prospective set: unbound structure released before 2024-05-08 (CryptoBench's newest entry); cryptic site seen only in bound "
         "structures released 2024-07-01 or later; at most 20% of the site\ntouched any earlier ligand. Proteins with a homolog among the "
         "newer pretraining structures excluded (26). Final model: 8-seed ensemble, never trained or tuned on these proteins.",
         ha="center", fontsize=8, color=INK2)
fig.savefig(H / "fig_prospective.png", dpi=200, bbox_inches="tight"); print("saved")

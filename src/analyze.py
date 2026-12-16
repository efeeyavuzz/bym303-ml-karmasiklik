"""raw_runs.csv -> özet tablolar (mean ± std), log-log eğimler ve makale şekilleri.

Kullanım: python analyze.py [--raw ../results/raw_runs.csv]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES, MODELS, RAW_CSV, RESULTS  # noqa: E402

# Doğrulanmış kategorik palet (7 slot, sabit sıra) + baskı/CVD için ikincil kodlama (işaretçi, çizgi).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LINES = ["-", "--", "-.", ":", "-", "--", "-."]
STYLE = {m: dict(color=c, marker=k, linestyle=ls, markersize=4.5, linewidth=1.4)
         for m, c, k, ls in zip(MODELS, COLORS, MARKERS, LINES)}
LABEL_TR = {"LogReg": "Lojistik Regresyon", "KNN": "KNN", "SVM": "SVM (RBF)",
            "DecisionTree": "Karar Ağacı", "RandomForest": "Rastgele Orman",
            "LightGBM": "LightGBM", "XGBoost": "XGBoost"}

METRICS = ["fit_time_s", "inf_time_s", "inf_latency_us", "fit_cpu_s", "inf_cpu_s",
           "fit_delta_rss_mb", "inf_delta_rss_mb", "fit_peak_rss_mb", "inf_peak_rss_mb",
           "fit_energy_j", "inf_energy_j", "fit_energy_est_j", "inf_energy_est_j",
           "fit_cpu_energy_j", "fit_ram_energy_j", "fit_gpu_idle_energy_j",
           "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
           "model_bytes", "param_count", "complexity_note", "n_pos_test", "n_train", "n_test"]

# Teorik beklenen üsler: T(n) ~ n^k (d sabit). Eğitim; inference için örnek başına gecikme.
THEORY = {
    "LogReg": ("O(n·d·I)", 1.0, "O(d)", 0.0),
    "KNN": ("O(n·d) (brute: veri saklanır)", 1.0, "O(n·d)", 1.0),
    "SVM": ("O(n²·d) – O(n³)", 2.0, "O(n_SV·d)", 1.0),
    "DecisionTree": ("O(n·d·log n)", 1.1, "O(derinlik)", 0.0),
    "RandomForest": ("O(T·n·√d·log n)", 1.1, "O(T·derinlik)", 0.0),
    "LightGBM": ("O(T·n·d) (histogram)", 1.0, "O(T·derinlik)", 0.0),
    "XGBoost": ("O(T·n·d) (histogram)", 1.0, "O(T·derinlik)", 0.0),
}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.edgecolor": "#666666", "savefig.dpi": 300,
})


def summarize(raw):
    g = raw.groupby(["model", "n"])[METRICS]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    s["runs"] = g.size()
    return s.reset_index()


def slopes(raw):
    """log10(metrik) = a + k·log10(n_train) en küçük kareler eğimi (model başına)."""
    rows = []
    for m in MODELS:
        d = raw[raw.model == m]
        if d.n.nunique() < 3:
            continue
        x = np.log10(d.n_train)
        row = {"model": m}
        for col, name in [("fit_time_s", "k_fit_time"), ("inf_latency_us", "k_inf_latency"),
                          ("fit_energy_j", "k_fit_energy"), ("fit_delta_rss_mb", "k_fit_mem"),
                          ("model_bytes", "k_model_size")]:
            yv = d[col].clip(lower=1e-9)
            row[name] = np.polyfit(x, np.log10(yv), 1)[0]
        th = THEORY[m]
        row.update({"theory_fit": th[0], "k_theory_fit": th[1],
                    "theory_inf": th[2], "k_theory_inf_latency": th[3],
                    "n_range": f"{d.n.min():,}–{d.n.max():,}"})
        rows.append(row)
    return pd.DataFrame(rows)


COL_W = 3.5  # IEEE tek sütun genişliği (inç)


def _legend(fig, ncol=4):
    h = [plt.Line2D([], [], **STYLE[m]) for m in MODELS]
    fig.legend(h, [LABEL_TR[m] for m in MODELS], loc="upper center", ncol=ncol,
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=0.8,
               handletextpad=0.4)


def _curve(ax, s, col, ylabel, title, logy=True):
    if logy:  # std > ortalama olan noktaların alt bıyığı log eksende grafiği ezmesin
        floor = s[f"{col}_mean"][s[f"{col}_mean"] > 0].min() / 4
    for m in MODELS:
        d = s[s.model == m].sort_values("n")
        if d.empty:
            continue
        mu, sd = d[f"{col}_mean"].to_numpy(), d[f"{col}_std"].fillna(0).to_numpy()
        lo = np.minimum(sd, mu * 0.999) if logy else sd
        ax.errorbar(d.n, mu, yerr=[lo, sd], capsize=2, elinewidth=0.7, **STYLE[m])
    ax.set_xscale("log")
    ns = sorted(s.n.unique())
    ax.set_xticks(ns, [f"{n / 1000:.0f}k" for n in ns])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)
    ax.set_xlabel("Veri boyutu n (örnek)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _pair(s, cols, fname, logy=(True, True)):
    """İki panel alt alta, tek sütun genişliğinde; lejant üstte bir kez."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.6), sharex=True)
    for ax, (col, yl, t), ly in zip(axes, cols, logy):
        _curve(ax, s, col, yl, t, ly)
    axes[0].set_xlabel("")
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=0.8)
    fig.savefig(FIGURES / fname, bbox_inches="tight")
    plt.close(fig)


def fig_tradeoff(s, n_common):
    """Toplam enerji (fit+inf) - PR-AUC; gri basamak çizgisi Pareto cephesi."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.8))
    for ax, n in zip(axes, [n_common, s.n.max()]):
        d = s[s.n == n]
        pts = []
        for m in MODELS:
            r = d[d.model == m]
            if r.empty:
                continue
            e = float(r.fit_energy_j_mean.iloc[0] + r.inf_energy_j_mean.iloc[0])
            p = float(r.pr_auc_mean.iloc[0])
            pts.append((e, p))
            st = STYLE[m]
            ax.errorbar(e, p, yerr=float(r.pr_auc_std.iloc[0]), color=st["color"],
                        elinewidth=0.7, capsize=2, zorder=2)
            ax.scatter(e, p, s=42, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1.0, zorder=3)
        front, best = [], -1.0
        for e, p in sorted(pts):
            if p > best:
                front.append((e, p))
                best = p
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color="#9a9a9a", linewidth=0.9, linestyle="--", zorder=1)
        ax.set_xscale("log")
        ax.set_xlabel("Toplam enerji, eğitim + tahmin (J, log)")
        ax.set_ylabel("PR-AUC")
        ax.set_title(f"({'ab'[list(axes).index(ax)]}) n = {n:,}".replace(",", "."))
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=0.8)
    fig.savefig(FIGURES / "fig6_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def fig_energy_check(raw):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m in MODELS:
        d = raw[raw.model == m]
        ax.scatter(d.fit_energy_est_j, d.fit_cpu_energy_j, s=10, color=STYLE[m]["color"],
                   marker=STYLE[m]["marker"], label=LABEL_TR[m], alpha=0.8, linewidths=0)
    lim = [raw.fit_energy_est_j.clip(lower=1e-4).min() * 0.8, raw.fit_cpu_energy_j.max() * 1.2]
    ax.plot(lim, lim, color="#999999", linewidth=0.8, linestyle="--", label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tahmin: TDP × CPU süresi / çekirdek (J)")
    ax.set_ylabel("CodeCarbon CPU enerjisi (J)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_energy_validation.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_CSV))
    a = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(a.raw)
    s = summarize(raw)
    s.to_csv(RESULTS / "summary.csv", index=False)
    sl = slopes(raw)
    sl.to_csv(RESULTS / "slopes.csv", index=False)

    _pair(s, [("fit_time_s", "Süre (s)", "(a) Eğitim süresi"),
              ("inf_latency_us", "Gecikme (µs/örnek)", "(b) Örnek başına tahmin süresi")],
          "fig1_time.png")
    _pair(s, [("fit_delta_rss_mb", "Tepe RSS artışı (MB)", "(a) Eğitim tepe bellek"),
              ("model_bytes", "Bayt", "(b) Model boyutu (serileştirilmiş)")], "fig2_memory.png")
    _pair(s, [("fit_energy_j", "Enerji (J)", "(a) Eğitim enerjisi"),
              ("inf_energy_j", "Enerji (J)", "(b) Tahmin enerjisi (tüm test kümesi)")],
          "fig3_energy.png")
    _pair(s, [("f1", "F1", "(a) F1 (pozitif sınıf)"), ("pr_auc", "PR-AUC", "(b) PR-AUC")],
          "fig4_performance.png", logy=(False, False))
    _pair(s, [("inf_time_s", "Süre (s)", "(a) Tahmin süresi (tüm test kümesi)"),
              ("fit_peak_rss_mb", "Tepe RSS (MB)", "(b) Eğitim sırasında süreç tepe RSS")],
          "fig5_inference_peakmem.png")
    n_all = max(n for n in s.n.unique() if s[s.n == n].model.nunique() == len(MODELS))
    fig_tradeoff(s, n_all)
    fig_energy_check(raw)
    print(sl.round(2).to_string())
    print(f"Özet: {len(s)} satır, şekiller -> {FIGURES}")


if __name__ == "__main__":
    main()

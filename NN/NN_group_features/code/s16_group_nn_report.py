"""
Stage 16 -- Numbers, tables and figures for the neural-network part on the
group's 285 features (LaTeX report, Beamer slides, speech).

Reads (refits nothing):
  out/nn_metrics_gmlp*.csv          MLP on the 285 group features (stage 12)
  out/nn_metrics_gmlp_noreg.csv     same MLP with the stage-12 default settings
  out/nn_metrics_cnn*.csv           Seq-CNN on raw minute data (stage 12)
  out/group_ref_metrics.csv         Ridge / XGBoost on the same 285 features (15)
  out/econ_benchmarks.csv           HAR-ToD benchmark (stage 09)
  out/gmlp_tuning.csv               inner-validation tuning record
  out/*predictions*.parquet         July row-level forecasts (ensembles, ToD)

Writes report_nn/gen/*.tex (macros + tables) and report_nn/figs/*.pdf.
Only the July rows (86k x 3 horizons) are ever loaded at row level.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, HORIZONS, OUT, ROOT, reg_metrics

DST = ROOT / "report_nn"
GEN, FIG = DST / "gen", DST / "figs"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NAMES = {"HAR-ToD": "HAR-ToD", "ridge": "Ridge", "xgb": "XGBoost",
         "mlp": "MLP", "cnn": "Seq-CNN", "mlp_noreg": "MLP (untuned)"}
ORDER = ["HAR-ToD", "ridge", "xgb", "mlp", "cnn"]
COL = {"HAR-ToD": "#9aa0a6", "ridge": "#4c78a8", "xgb": "#f58518",
       "mlp": "#54a24b", "cnn": "#b279a2", "mlp_noreg": "#a8d5a2"}

# ----------------------------------------------------------------------
# fold-level metrics
# ----------------------------------------------------------------------
eco = pd.read_csv(OUT / "econ_benchmarks.csv")
eco = eco[eco.model == "HAR-ToD"]
M = pd.concat([eco, pd.read_csv(OUT / "group_ref_metrics.csv"),
               pd.read_csv(OUT / "nn_metrics_gmlp.csv"),
               pd.read_csv(OUT / "nn_metrics_cnn.csv"),
               pd.read_csv(OUT / "nn_metrics_gmlp_noreg.csv")
               .assign(model="mlp_noreg")], ignore_index=True)
JUL, CV = M[M.fold == "final"], M[M.fold != "final"]


def grid(d, met):
    return d.groupby(["model", "H"])[met].mean().unstack("H")


R2J, R2C = grid(JUL, "R2_vs_base"), grid(CV, "R2_vs_base")
QLJ, SPJ, QLC = grid(JUL, "QLIKE"), grid(JUL, "Spearman"), grid(CV, "QLIKE")
FOLD15 = CV[CV.H == 15].pivot_table(index="model", columns="fold",
                                    values="R2_vs_base")

seeds = {}
for tag, mdl in [("_gmlp", "MLP"), ("_gmlp_seed1", "MLP"),
                 ("_gmlp_seed2", "MLP"), ("_cnn", "Seq-CNN"),
                 ("_cnn_seed1", "Seq-CNN")]:
    d = pd.read_csv(OUT / f"nn_metrics{tag}.csv")
    d = d[d.fold == "final"].set_index("H").R2_vs_base
    seeds.setdefault(mdl, []).append(d)
SEED = {m: pd.concat(v, axis=1) for m, v in seeds.items()}
TUN = pd.read_csv(OUT / "gmlp_tuning.csv")
TUN["mean"] = TUN[["val_mse_f1", "val_mse_f2"]].mean(1)
TRN = pd.read_csv(OUT / "nn_training_gmlp.csv")

# own 95-feature results for the feature-set comparison
own = pd.read_csv(OUT / "metrics_all.csv")
own = own[(own.pipeline == "pooled") & own.model.isin(["ridge", "xgb"])
          & (own.fold == "final")]
own = pd.concat([own, pd.read_csv(OUT / "nn_metrics_mlp.csv")
                 .query("fold == 'final'")])
OWN = own.pivot_table(index="model", columns="H", values="R2_vs_base")

# ----------------------------------------------------------------------
# July row level: ensembles, error correlation, time of day
# ----------------------------------------------------------------------
def nnp(tag, name):
    p = pd.read_parquet(OUT / f"nn_predictions{tag}.parquet")
    p = p[p.fold == "final"].drop(columns=["fold", "model"])
    p["H"] = p.H.astype(int)
    return p.rename(columns={"pred": name})


J = nnp("_gmlp", "mlp").merge(nnp("_cnn", "cnn")[["H", "asset", "ts", "cnn"]],
                              on=["H", "asset", "ts"])
gr = pd.read_parquet(OUT / "group_ref_predictions.parquet")
gr["H"] = gr.H.astype(int)
gr = gr.pivot_table(index=["H", "asset", "ts"], columns="model",
                    values="pred").reset_index()
J = J.merge(gr, on=["H", "asset", "ts"], how="left")
assert J[["ridge", "xgb"]].notna().all().all(), "July row alignment failed"
base = pd.read_parquet(CACHE / "features.parquet",
                       columns=["asset", "ts"] + [f"base{H}" for H in HORIZONS])
J = J.merge(base, on=["asset", "ts"], how="left")
J["base_raw"] = np.select([J.H == h for h in HORIZONS],
                          [J[f"base{h}"] for h in HORIZONS])
J = J.drop(columns=[f"base{h}" for h in HORIZONS])

ENS = {"Ridge + MLP": ["ridge", "mlp"],
       "Ridge + Seq-CNN": ["ridge", "cnn"],
       "MLP + Seq-CNN": ["mlp", "cnn"],
       "Ridge + MLP + Seq-CNN": ["ridge", "mlp", "cnn"],
       "All four learned models": ["ridge", "xgb", "mlp", "cnn"]}
ens_rows = {}
for name, cols in ENS.items():
    r = {}
    for H in HORIZONS:
        d = J[J.H == H]
        m = reg_metrics(d.y, d[cols].mean(1), d.base_raw, d.base_f, d.rv)
        r[H] = m["R2_vs_base"]
        if H == 15:
            r["QLIKE"] = m["QLIKE"]
    ens_rows[name] = r
ENSR = pd.DataFrame(ens_rows).T

d15 = J[J.H == 15]
err = pd.DataFrame({m: d15.y - d15[m] for m in ["ridge", "xgb", "mlp", "cnn"]})
CORR = err.corr()

d15 = d15.assign(bucket=(d15["mod"] // 30).clip(upper=12))
tod = {}
for b, g in d15.groupby("bucket"):
    sb = ((g.y - g.base_f) ** 2).sum()
    tod[b] = {m: 1 - ((g.y - g[m]) ** 2).sum() / sb
              for m in ["ridge", "xgb", "mlp", "cnn"]}
TOD = pd.DataFrame(tod).T

# ----------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "grid.linewidth": .6,
                     "legend.frameon": False})


def fig_bars():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, R, title in [(axs[0], R2J, "July test"),
                         (axs[1], R2C, "Mar-Jun validation (mean of 4 folds)")]:
        w = .16
        x = np.arange(3)
        for i, m in enumerate(ORDER):
            v = R.loc[m, list(HORIZONS)].to_numpy()
            ax.bar(x + (i - 2) * w, v, w * .92, color=COL[m], label=NAMES[m])
        ax.set_xticks(x, [f"H = {h} min" for h in HORIZONS])
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, .6)
    axs[0].set_ylabel("R$^2$ over trailing-RV baseline")
    axs[1].legend(ncol=1, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "g1_main.pdf")
    plt.close(fig)


def fig_folds():
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    folds = ["fold1", "fold2", "fold3", "fold4"]
    lab = ["Mar", "Apr", "May", "Jun"]
    for m in ["ridge", "xgb", "mlp", "cnn", "mlp_noreg"]:
        ax.plot(lab, FOLD15.loc[m, folds], marker="o", ms=3.5, color=COL[m],
                ls="--" if m == "mlp_noreg" else "-", label=NAMES[m])
    ax.plot(["Jul"], [R2J.loc["mlp", 15]], marker="*", ms=8, color=COL["mlp"])
    for m in ["ridge", "xgb", "cnn", "mlp_noreg"]:
        ax.plot(["Jul"], [R2J.loc[m, 15]], marker="o", ms=3.5, color=COL[m])
    ax.axvline(3.5, color="k", lw=.6, alpha=.4)
    ax.set_ylabel("R$^2$ over baseline, H = 15")
    ax.set_xlabel("evaluation month (Jul = held-out test)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.22))
    fig.tight_layout()
    fig.savefig(FIG / "g2_folds.pdf")
    plt.close(fig)


def fig_tod():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    lab = [f"{9 + (30 + 30 * b) // 60}:{(30 + 30 * b) % 60:02d}"
           for b in TOD.index]
    for m in ["ridge", "xgb", "mlp", "cnn"]:
        ax.plot(range(len(TOD)), TOD[m], marker="o", ms=3, color=COL[m],
                label=NAMES[m])
    ax.set_xticks(range(len(TOD))[::2], lab[::2])
    ax.set_ylabel("R$^2$ over baseline, H = 15")
    ax.set_xlabel("time of day (start of 30-min bucket), July")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "g3_tod.pdf")
    plt.close(fig)


def fig_tuning():
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    t = TUN.copy()
    lab = [v.split(" ")[0] for v in t.variant]
    c = ["#54a24b" if "chosen" in v else "#c7c7c7" for v in t.variant]
    ax.bar(lab, t["mean"], color=c)
    ax.set_ylim(.21, .245)
    ax.set_ylabel("inner-validation MSE\n(standardised, folds 1-2)")
    ax.set_xlabel("MLP setting (0 = default; F = chosen)")
    fig.tight_layout()
    fig.savefig(FIG / "g4_tuning.pdf")
    plt.close(fig)


for f in (fig_bars, fig_folds, fig_tod, fig_tuning):
    f()

# ----------------------------------------------------------------------
# LaTeX: macros and tables
# ----------------------------------------------------------------------
def f3(x):
    return f"{x:.3f}"


mac = {}
for m, key in [("HAR-ToD", "Tod"), ("ridge", "Ridge"), ("xgb", "Xgb"),
               ("mlp", "Mlp"), ("cnn", "Cnn"), ("mlp_noreg", "Noreg")]:
    for H, hk in zip(HORIZONS, ["A", "B", "C"]):
        mac[f"J{key}{hk}"] = f3(R2J.loc[m, H])
        mac[f"C{key}{hk}"] = f3(R2C.loc[m, H])
    mac[f"QJ{key}"] = f3(QLJ.loc[m, 15])
for fold, fk in zip(["fold1", "fold2", "fold3", "fold4"], "ABCD"):
    for m, key in [("ridge", "Ridge"), ("xgb", "Xgb"), ("mlp", "Mlp"),
                   ("cnn", "Cnn"), ("mlp_noreg", "Noreg")]:
        mac[f"F{key}{fk}"] = f3(FOLD15.loc[m, fold])
mlp_s = SEED["MLP"].loc[15]
mac["MlpSeedLo"], mac["MlpSeedHi"] = f3(mlp_s.min()), f3(mlp_s.max())
cnn_s = SEED["Seq-CNN"].loc[15]
mac["CnnSeedLo"], mac["CnnSeedHi"] = f3(cnn_s.min()), f3(cnn_s.max())
best_ens = ENSR[15].idxmax()
mac["EnsBestName"] = best_ens
for H, hk in zip(HORIZONS, "ABC"):
    mac[f"EnsBest{hk}"] = f3(ENSR.loc[best_ens, H])
    mac[f"EnsAll{hk}"] = f3(ENSR.loc["Ridge + MLP + Seq-CNN", H])
mac["CorrRidgeMlp"] = f"{CORR.loc['ridge', 'mlp']:.2f}"
mac["CorrRidgeCnn"] = f"{CORR.loc['ridge', 'cnn']:.2f}"
mac["CorrMlpCnn"] = f"{CORR.loc['mlp', 'cnn']:.2f}"
mac["OwnMlpB"], mac["OwnXgbB"] = f3(OWN.loc["mlp", 15]), f3(OWN.loc["xgb", 15])
mac["OwnRidgeB"] = f3(OWN.loc["ridge", 15])
mac["MlpParams"] = f"{int(TRN.n_params.iloc[0]):,}".replace(",", "{,}")
mac["MlpSecs"] = str(int(TRN.seconds.sum()))
mac["CnnShareCV"] = f"{R2C.loc['cnn', 15] / R2C.loc['ridge', 15] * 100:.0f}"
mac["CnnShareJ"] = f"{R2J.loc['cnn', 15] / R2J.loc['ridge', 15] * 100:.0f}"
with open(GEN / "numbers.tex", "w") as fh:
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def bold_max(vals):
    mx = max(vals)
    return [f"\\textbf{{{v:.3f}}}" if abs(v - mx) < 5e-4 else f"{v:.3f}"
            for v in vals]


def tab_main():
    rows = []
    cols = {}
    for H in HORIZONS:
        cols[("J", H)] = bold_max([R2J.loc[m, H] for m in ORDER])
        cols[("C", H)] = bold_max([R2C.loc[m, H] for m in ORDER])
    qmin = min(QLJ.loc[m, 15] for m in ORDER)
    for i, m in enumerate(ORDER):
        q = QLJ.loc[m, 15]
        qs = f"\\textbf{{{q:.3f}}}" if abs(q - qmin) < 5e-4 else f"{q:.3f}"
        inp = {"HAR-ToD": "past RV", "ridge": "285 feat.",
               "xgb": "285 feat.", "mlp": "285 feat.",
               "cnn": "raw 60 min"}[m]
        rows.append(f"{NAMES[m]} & {inp} & " + " & ".join(
            cols[("J", H)][i] for H in HORIZONS) + f" & {qs} & " + " & ".join(
            cols[("C", H)][i] for H in HORIZONS) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{llccccccc}}
\toprule
 & & \multicolumn{{4}}{{c}}{{July test}} & \multicolumn{{3}}{{c}}{{Mar--Jun validation (mean)}}\\
\cmidrule(lr){{3-6}}\cmidrule(lr){{7-9}}
Model & Input & $H{{=}}5$ & $H{{=}}15$ & $H{{=}}30$ & QLIKE$_{{15}}$ & $H{{=}}5$ & $H{{=}}15$ & $H{{=}}30$\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


def tab_folds():
    rows = []
    for m in ["ridge", "xgb", "mlp", "cnn", "mlp_noreg"]:
        v = [FOLD15.loc[m, f] for f in ["fold1", "fold2", "fold3", "fold4"]]
        rows.append(f"{NAMES[m]} & " + " & ".join(f"{x:.3f}" for x in v)
                    + f" & {np.std(v):.3f} & {R2J.loc[m, 15]:.3f}" + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lcccccc}}
\toprule
Model ($H=15$) & Mar & Apr & May & Jun & s.d. & Jul (test)\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


def tab_tuning():
    rows = []
    for _, r in TUN.iterrows():
        name = r.variant.replace("(", "").replace(")", "")
        b = r'\rowcolor{green!10}' if "chosen" in r.variant else ""
        rows.append(f"{b}{name} & {r.dropout:g} & {r.input_dropout:g} & "
                    f"{r.weight_decay:.0e} & {r.lr:.0e} & "
                    f"{r.val_mse_f1:.4f} & {r.val_mse_f2:.4f} & "
                    f"{r['mean']:.4f}" + r" \\")
    body = "\n".join(rows).replace("e-0", "e-")
    return rf"""\begin{{tabular}}{{lccccccc}}
\toprule
Setting & dropout & input drop & weight decay & lr & val MSE f1 & val MSE f2 & mean\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


def tab_ens():
    rows = []
    for name in ENSR.index:
        r = ENSR.loc[name]
        rows.append(f"{name} & " + " & ".join(f"{r[H]:.3f}" for H in HORIZONS)
                    + f" & {r['QLIKE']:.3f}" + r" \\")
    single = max(ORDER[1:], key=lambda m: R2J.loc[m, 15])
    rows.insert(0, f"Best single model ({NAMES[single]}) & " + " & ".join(
        f"{R2J.loc[single, H]:.3f}" for H in HORIZONS)
        + f" & {QLJ.loc[single, 15]:.3f}" + r" \\ \midrule")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lcccc}}
\toprule
Equal-weight average (July) & $H{{=}}5$ & $H{{=}}15$ & $H{{=}}30$ & QLIKE$_{{15}}$\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


def tab_seeds():
    rows = []
    for m, D in SEED.items():
        for j in range(D.shape[1]):
            rows.append(f"{m} & {j} & " + " & ".join(
                f"{D.iloc[k, j]:.3f}" for k in range(3)) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lcccc}}
\toprule
Model & seed & $H{{=}}5$ & $H{{=}}15$ & $H{{=}}30$\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


def tab_featset():
    rows = []
    for m in ["ridge", "xgb", "mlp"]:
        rows.append(f"{NAMES[m]} & {OWN.loc[m, 15]:.3f} & {R2J.loc[m, 15]:.3f}"
                    f" & {R2J.loc[m, 15] - OWN.loc[m, 15]:+.3f}" + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{tabular}}{{lccc}}
\toprule
July, $H=15$ & our 95 features & group's 285 features & change\\
\midrule
{body}
\bottomrule
\end{{tabular}}"""


for name, fn in [("tab_main", tab_main), ("tab_folds", tab_folds),
                 ("tab_tuning", tab_tuning), ("tab_ens", tab_ens),
                 ("tab_seeds", tab_seeds), ("tab_featset", tab_featset)]:
    (GEN / f"{name}.tex").write_text(fn() + "\n")

print("July R2\n", R2J.round(3), "\nCV R2\n", R2C.round(3))
print("ensembles\n", ENSR.round(3))
print("error corr H15\n", CORR.round(2))
print("ToD\n", TOD.round(3))
print("own features (July)\n", OWN.round(3))
print("macros:", len(mac), "->", GEN)

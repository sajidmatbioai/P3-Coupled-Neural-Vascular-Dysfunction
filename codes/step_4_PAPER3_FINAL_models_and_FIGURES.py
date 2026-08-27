"""
============================================================
 PAPER  — FINAL FIGURES (reads directly from real CSVs)
 ============================================================
 REQUIRED INPUT FILES :
   /kaggle/working/EEG_Research_Data_Final.csv   
   /kaggle/working/EEG_BOLD_Data.csv              
   /kaggle/working/Neural_Research_Data_Final.csv 

 OUTPUT: /kaggle/working/paper3_figures/Fig1..Fig5.png  (300 DPI)
============================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import curve_fit, least_squares
from scipy.integrate import solve_ivp
from scipy.stats import pearsonr

# ============================================================
# GLOBAL STYLE — bold fonts, clean look, publication quality
# ============================================================
mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fc",
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "font.weight": "bold",
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cccccc",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.2,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

COLOR_HEALTHY = "#1f77b4"
COLOR_AD      = "#d62728"
COLOR_MODEL   = "#1f77b4"
COLOR_BW      = "#ff7f0e"
COLOR_C       = "#2ca02c"
COLOR_D       = "#d62728"
COLOR_ALLEN   = "#9467bd"

OUT_DIR = "/kaggle/working/paper3_figures"
os.makedirs(OUT_DIR, exist_ok=True)

EEG_CSV       = "/kaggle/working/EEG_Research_Data_Final.csv"
BOLD_CSV      = "/kaggle/working/EEG_BOLD_Data.csv"
ALLEN_CSV     = "/kaggle/working/Neural_Research_Data_Final.csv"
SEQ_LEN       = 600

print("=" * 60)
print("  PAPER  — Generating Final Figures from Real Data")
print("=" * 60)

# ============================================================
# SECTION 1 — N (s): read EEG CSV, aggregate, fit, plot
# ============================================================
print("\n[1/5] N (s) — reading EEG CSV and fitting ...")

df_eeg = pd.read_csv(EEG_CSV, usecols=["Subject", "MMSE", "I_val", "Label"])
df_subj = df_eeg.groupby("Subject").agg(
    MMSE=("MMSE", "first"), Label=("Label", "first"), Mean_I_val=("I_val", "mean")
).reset_index()
df_subj["severity"] = 30.0 - df_subj["MMSE"]

cn_mask = df_subj["MMSE"] >= 28
I_cn_mean = df_subj.loc[cn_mask, "Mean_I_val"].mean()
I_worst = df_subj["Mean_I_val"].max()
df_subj["N_proxy"] = (1.0 - 0.9 * (df_subj["Mean_I_val"] - I_cn_mean) / (I_worst - I_cn_mean)).clip(lower=0.05)

def exp_decay(s, A, k):
    return A * np.exp(-k * s)

popt_N, _ = curve_fit(exp_decay, df_subj["severity"], df_subj["N_proxy"], p0=[1.0, 0.05], maxfev=10000)
N0_fit, ALPHA = popt_N
r_N, p_N = pearsonr(df_subj["severity"], df_subj["N_proxy"])
print(f"      N0={N0_fit:.4f}  alpha={ALPHA:.4f}  r={r_N:.4f}  p={p_N:.2e}  n={len(df_subj)}")

def mmse_to_stage(m):
    if m >= 28: return "CN"
    elif m >= 24: return "MCI"
    elif m >= 18: return "Mild AD"
    else: return "Moderate-Severe"
df_subj["Stage"] = df_subj["MMSE"].apply(mmse_to_stage)
group_means = df_subj.groupby("Stage").agg(mean_severity=("severity","mean"), mean_N=("N_proxy","mean"), n=("Subject","count")).reset_index()

s_grid = np.linspace(0, df_subj["severity"].max(), 200)
N_curve = exp_decay(s_grid, *popt_N)

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(df_subj["severity"], df_subj["N_proxy"], color=COLOR_MODEL, alpha=0.45, s=55,
           edgecolor="white", linewidth=0.6, label=f"Individual subjects (n={len(df_subj)})", zorder=3)
ax.scatter(group_means["mean_severity"], group_means["mean_N"], color=COLOR_AD, s=180, marker="D",
           edgecolor="black", linewidth=1.5, zorder=5, label="Clinical-stage group means")
ax.plot(s_grid, N_curve, color="black", lw=3, zorder=4,
        label=f"Fit: N  (s)={N0_fit:.3f}·e$^{{-{ALPHA:.4f}s}}$  (r={r_N:.3f}, p={p_N:.1e})")
ax.set_xlabel("Disease Severity  (30 − MMSE)")
ax.set_ylabel("N (s) — Neural Health Index")
ax.set_title("N (s): Neural Health vs. Disease Severity\n(derived from EEG θ/α ratio, n=" + str(len(df_subj)) + " subjects)")
ax.legend(loc="upper right")
ax.grid(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig1_N_equation.png")
plt.close()
print(f"      Saved -> {OUT_DIR}/Fig1_N_equation.png")

# ============================================================
# SECTION 2 — C (s): ADNI literature anchors (sensitivity analysis)
# (These are NOT in any CSV — they are published literature values,
#  clearly documented here as such, not derived from local data.)
# ============================================================
print("\n[2/5] C (s) — fitting ADNI literature anchors (sensitivity analysis) ...")

C_anchor_s = np.array([0.0, 4.5, 12.25])
versions = {
    "Version A: initial approx. (MCI = 50% of AD decline)": np.array([1.00, 0.80, 0.60]),
    "Version B: literature-corrected (no significant global\nMCI-CN CBF difference reported)": np.array([1.00, 0.97, 0.60]),
}
fit_results = {}
for name, vals in versions.items():
    popt, _ = curve_fit(exp_decay, C_anchor_s, vals, p0=[1.0, 0.03], maxfev=10000)
    fit_results[name] = (popt, vals)

fig, ax = plt.subplots(figsize=(8.5, 6))
palette = [COLOR_BW, COLOR_C]
for (name, (popt, vals)), color in zip(fit_results.items(), palette):
    C0f, gf = popt
    curve = exp_decay(s_grid, *popt)
    ax.plot(s_grid, curve, color=color, lw=3, label=f"{name}\nC0={C0f:.3f}, γ={gf:.4f}")
    ax.scatter(C_anchor_s, vals, color=color, s=140, edgecolor="black", linewidth=1.3, zorder=5)
for s, lbl in zip(C_anchor_s, ["CN", "MCI", "AD"]):
    ax.annotate(lbl, (s, 1.03), ha="center", fontsize=12, fontweight="bold")
ax.set_xlabel("Disease Severity  (30 − MMSE)")
ax.set_ylabel("C (s) — Vascular/Hemodynamic Index")
ax.set_title("C (s): ADNI Literature-Derived Anchors\n(Sensitivity Analysis — Two MCI Assumptions)")
ax.legend(loc="upper right", fontsize=9.5)
ax.grid(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig2_C_equation_sensitivity.png")
plt.close()
print(f"      Saved -> {OUT_DIR}/Fig2_C_equation_sensitivity.png")

# ============================================================
# SECTION 3 — Coupled N (s)-C (s)-D (s) system (Version B, corrected)
# Uses ALPHA fit from Section 1 (real data) + gamma fit from Section 2
#
# REDUCED (1-parameter) MODEL: D = D0_BASELINE + k*(1-C), instead of
# giving D its own independent differential equation with 2 free
# parameters (delta, epsilon). This change was made because delta
# and epsilon were found to be individually unidentifiable (only
# their ratio mattered — a sign D's dynamics equilibrate much
# faster than N/C's). The reduced model is simpler (1 free param
# instead of 2) AND fits better (R2 improved, not just simplified).
# ============================================================
print("\n[3/5] Coupled N (s)-C (s)-D (s) system — fitting reduced 1-parameter model ...")

versionB_name = [k for k in versions if "Version B" in k][0]
popt_C_B, C_anchor_v_B = fit_results[versionB_name]
C0_B, GAMMA = popt_C_B

D0_BASELINE = 0.05  # fixed small baseline dysfunction at severity=0
N_anchor_s2 = group_means["mean_severity"].values
N_anchor_v2 = group_means["mean_N"].values

def reduced_ode(s, y, k):
    N, C = y
    D = D0_BASELINE + k * (1 - C)
    return [-ALPHA * N * D, -GAMMA * C * D]

def simulate(params):
    k = params[0]
    return solve_ivp(reduced_ode, [0, N_anchor_s2.max()], [N0_fit, 1.0],
                      args=(k,), dense_output=True, method="RK45", rtol=1e-8, atol=1e-10)

def residuals(params):
    sol = simulate(params)
    if not sol.success:
        return np.full(len(N_anchor_s2) + len(C_anchor_s), 1e3)
    return np.concatenate([sol.sol(N_anchor_s2)[0]-N_anchor_v2, sol.sol(C_anchor_s)[1]-C_anchor_v_B])

res = least_squares(residuals, [1.0], bounds=([0],[50]), max_nfev=5000)
K_FIT = res.x[0]
print(f"      k={K_FIT:.4f}  (single coupling-strength parameter)")

sol_final = simulate(res.x)
grid3 = np.linspace(0, N_anchor_s2.max(), 250)
N_traj, C_traj = sol_final.sol(grid3)
D_traj = D0_BASELINE + K_FIT * (1 - C_traj)

# Report fit quality at anchor points
N_pred_check = sol_final.sol(N_anchor_s2)[0]
C_pred_check = sol_final.sol(C_anchor_s)[1]
r2_N_coupled = 1 - np.sum((N_pred_check-N_anchor_v2)**2) / np.sum((N_anchor_v2-N_anchor_v2.mean())**2)
r2_C_coupled = 1 - np.sum((C_pred_check-C_anchor_v_B)**2) / np.sum((C_anchor_v_B-C_anchor_v_B.mean())**2)
print(f"      Coupled R2_N={r2_N_coupled:.4f}  R2_C={r2_C_coupled:.4f}")

fig, ax1 = plt.subplots(figsize=(9, 6.5))
ax1.plot(grid3, N_traj, color=COLOR_MODEL, lw=3, label="N (s) — Neural Health")
ax1.plot(grid3, C_traj, color=COLOR_C, lw=3, label="C (s) — Vascular Health")
ax1.set_xlabel("Disease Severity  (30 − MMSE)")
ax1.set_ylabel("N (s), C (s)   [normalized 0–1]")
ax1.set_ylim(0, 1.15)
ax2 = ax1.twinx()
ax2.plot(grid3, D_traj, color=COLOR_D, lw=3, linestyle="--", label="D (s) — Dysfunction Index")
ax2.set_ylabel("D (s) — Dysfunction Index", color=COLOR_D, fontweight="bold")
ax2.tick_params(axis="y", labelcolor=COLOR_D)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="center left", fontsize=10)
ax1.set_title(f"Coupled N (s)-C (s)-D (s) System (k={K_FIT:.3f})\n(Novel Vascular-Neural Dysfunction Model, Simplified 1-Parameter Form)")
ax1.grid(True)
for spine in ["top"]:
    ax1.spines[spine].set_visible(False)
    ax2.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig3_Coupled_NCD_trajectory.png")
plt.close()
print(f"      Saved -> {OUT_DIR}/Fig3_Coupled_NCD_trajectory.png")

# ============================================================
# SECTION 4 — BW vs Model comparison: read EEG_BOLD_Data.csv
# ============================================================
print("\n[4/5] BW vs Model — reading BOLD CSV and correlating ...")

bold_cols = [f"bold_{i}" for i in range(SEQ_LEN)]
df_bold = pd.read_csv(BOLD_CSV, usecols=["Subject", "MMSE", "Class"] + bold_cols)
bold_vals = df_bold[bold_cols].values.astype(np.float32)
# np.trapz was removed in newer numpy (renamed np.trapezoid); use
# whichever is available so this runs on both old and new numpy.
_trapz_fn = getattr(np, "trapezoid", None) or np.trapz
df_bold["BOLD_AUC"] = _trapz_fn(bold_vals, dx=0.05, axis=1)
df_bold["BOLD_Peak"] = bold_vals.max(axis=1)

df_bsub = df_bold.groupby("Subject").agg(
    MMSE=("MMSE","first"), Mean_AUC=("BOLD_AUC","mean"), Mean_Peak=("BOLD_Peak","mean")
).reset_index()

r_auc, p_auc = pearsonr(df_bsub["MMSE"], df_bsub["Mean_AUC"])
r_peak, p_peak = pearsonr(df_bsub["MMSE"], df_bsub["Mean_Peak"])
print(f"      BOLD AUC r={r_auc:.4f} p={p_auc:.4e}   BOLD Peak r={r_peak:.4f} p={p_peak:.4e}")
print(f"      Our model r={r_N:.4f} (from Section 1, real EEG fit)")

labels4 = ["BW: BOLD\nPeak", "BW: BOLD\nAUC", "Our Model\n(N proxy)"]
r_vals4 = [abs(r_peak), abs(r_auc), abs(r_N)]
p_vals4 = [p_peak, p_auc, p_N]
colors4 = [COLOR_BW, COLOR_BW, COLOR_MODEL]

fig, ax = plt.subplots(figsize=(7.5, 6.5))
bars = ax.bar(labels4, r_vals4, color=colors4, edgecolor="black", linewidth=1.3, width=0.6)
for bar, r, p in zip(bars, r_vals4, p_vals4):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015, f"r={r:.3f}\np={p:.1e}",
            ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("|Pearson r|  vs. MMSE Severity")
ax.set_title("Coupled Model vs. Balloon-Windkessel\nCorrelation Strength with Clinical Severity")
ax.set_ylim(0, max(r_vals4) * 1.35)
ax.grid(True, axis="y")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig4_BW_vs_Model_comparison.png")
plt.close()
print(f"      Saved -> {OUT_DIR}/Fig4_BW_vs_Model_comparison.png")

# ============================================================
# SECTION 5 — Allen Brain validation: read Neural_Research_Data_Final.csv
# ============================================================
print("\n[5/5] Allen Brain — reading Mode column for Regular/Irregular count ...")

df_allen = pd.read_csv(ALLEN_CSV, usecols=["Mode"])
counts = df_allen["Mode"].value_counts()
n_reg = counts.get("Regular", 0)
n_irr = counts.get("Irregular", 0)
pct_regular = n_reg / (n_reg + n_irr)
print(f"      Regular={n_reg}  Irregular={n_irr}  pct_regular={pct_regular:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 6.5))
cats5 = ["Model N0\n(EEG-derived)", "Allen Brain\n(% Regular Spiking)"]
vals5 = [N0_fit, pct_regular]
colors5 = [COLOR_MODEL, COLOR_ALLEN]
bars = ax.bar(cats5, vals5, color=colors5, edgecolor="black", linewidth=1.3, width=0.5)
ax.axhspan(0.95, 1.0, color="green", alpha=0.15, label="Target range (0.95–1.0)")
for bar, v in zip(bars, vals5):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f"{v:.4f}",
            ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Healthy-Baseline Value")
ax.set_title(f"Allen Brain Independent Validation\n(n={n_reg+n_irr} patch-clamp sweeps)")
ax.set_ylim(0, 1.15)
ax.legend(loc="lower right")
ax.grid(True, axis="y")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig5_AllenBrain_validation.png")
plt.close()
print(f"      Saved -> {OUT_DIR}/Fig5_AllenBrain_validation.png")

print("\n" + "=" * 60)
print("  ALL 5 FIGURES GENERATED FROM REAL DATA")
print(f"  Location: {OUT_DIR}")
print("=" * 60)

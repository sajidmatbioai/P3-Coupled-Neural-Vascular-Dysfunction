"""
============================================================
 Step 5 — In-Silico Intervention-Sensitivity Simulation
 Paper  — Translational Extension (matches Papers 4/5/6 series)
 ============================================================
 IMPORTANT FRAMING CONSTRAINT (must appear in Methods/Discussion
 before any intervention-timing figure or claim, per the series-wide
 standard set across Papers 3-6):

   "This is an in-silico sensitivity analysis illustrating how the
   coupled model responds to hypothetical parameter modification,
   intended to generate hypotheses about intervention timing, not a
   validated pharmacokinetic or clinical prediction."

 WHAT THIS DOES:
   Takes the already-fitted baseline model (alpha, gamma, k from
   Steps 1-3) and asks: if a hypothetical intervention reduced the
   coupling-strength parameter k (representing the strength of the
   vascular-neural mutual-damage feedback) starting at some disease
   severity, how much would neural health (N) be preserved by
   severity=20, compared to no intervention at all?

   The intervention is swept across:
     - effect_size: 10% to 50% reduction in k
     - s_start: intervention timing, from severity 0 (CN) to 15
       (moderate AD)

 OUTPUT: Figure 6 (sensitivity heatmap) + a compact numeric summary
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.integrate import solve_ivp

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "figure.facecolor": "white",
    "font.weight": "bold", "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 13, "axes.labelweight": "bold",
})

# ============================================================
# BASELINE FITTED PARAMETERS (from Steps 1-3, already validated)
# ============================================================
ALPHA = 0.0260          # N (s) decay rate, from EEG (n=65, p<0.0001)
GAMMA = 0.0396           # C (s) decay rate, literature-corrected version
K0 = 8.109              # coupling-strength parameter (reduced 1-param model)
N0 = 0.9868              # N at severity=0
D0_BASELINE = 0.05       # fixed small baseline dysfunction
SEVERITY_MAX = 20.0

OUT_DIR = "/kaggle/working/paper3_figures"
import os
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# INTERVENTION MODEL
# ============================================================
def ode_with_intervention(s, y, k_baseline, effect_size, s_start):
    """Same coupled N-C-D system as Step 3, but k is reduced by
    effect_size starting at severity = s_start (the intervention
    timing). Before s_start, k behaves exactly as the validated
    baseline model."""
    N, C = y
    k = k_baseline * (1 - effect_size) if s >= s_start else k_baseline
    D = D0_BASELINE + k * (1 - C)
    dN = -ALPHA * N * D
    dC = -GAMMA * C * D
    return [dN, dC]

def simulate(effect_size, s_start):
    return solve_ivp(
        ode_with_intervention, [0, SEVERITY_MAX], [N0, 1.0],
        args=(K0, effect_size, s_start),
        dense_output=True, method="RK45", rtol=1e-8, atol=1e-10, max_step=0.1,
    )

print("=" * 60)
print("  Step 5 — Intervention-Sensitivity Simulation")
print("  (Hypothesis-generating only, NOT a clinical prediction)")
print("=" * 60)

N_baseline_end = simulate(0.0, 0.0).sol(SEVERITY_MAX)[0]
print(f"\n  Baseline (no intervention) N at severity=20: {N_baseline_end:.4f}")

# ============================================================
# TABLE — benefit at named clinical stages
# ============================================================
intervention_stages = {
    "CN (severity=0)": 0.0,
    "MCI (severity=4.5)": 4.5,
    "Mild-AD (severity=9.5)": 9.5,
}
effect_sizes_table = [0.1, 0.2, 0.3, 0.4, 0.5]

print(f"\n  {'Stage':25s} {'Effect Size':12s} {'N at sev=20':14s} {'Benefit':10s}")
for stage_name, s_start in intervention_stages.items():
    for eff in effect_sizes_table:
        N_end = simulate(eff, s_start).sol(SEVERITY_MAX)[0]
        benefit = N_end - N_baseline_end
        print(f"  {stage_name:25s} {eff:<12.1f} {N_end:<14.4f} {benefit:<+10.4f}")

# ============================================================
# FULL SENSITIVITY MAP (Figure 6)
# ============================================================
print("\n  Building full sensitivity heatmap ...")
s_start_grid = np.linspace(0, 15, 25)
effect_grid = np.linspace(0.1, 0.5, 25)
benefit_map = np.zeros((len(effect_grid), len(s_start_grid)))

for i, eff in enumerate(effect_grid):
    for j, s_start in enumerate(s_start_grid):
        N_end = simulate(eff, s_start).sol(SEVERITY_MAX)[0]
        benefit_map[i, j] = N_end - N_baseline_end

fig, ax = plt.subplots(figsize=(9, 6.5))
im = ax.imshow(benefit_map, aspect="auto", origin="lower", cmap="viridis",
               extent=[s_start_grid.min(), s_start_grid.max(), effect_grid.min(), effect_grid.max()])
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Improvement in N (Neural Health) at severity=20\nrelative to no-intervention baseline", fontweight="bold")
ax.set_xlabel("Intervention Start (Disease Severity, 30 - MMSE)")
ax.set_ylabel("Hypothetical Effect Size (fractional reduction in k)")
ax.set_title("Figure 6 | In-Silico Intervention-Timing Sensitivity Analysis\n(Hypothesis-Generating Simulation, Not a Clinical Prediction)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig6_Intervention_Sensitivity.png")
plt.close()
print(f"  Saved -> {OUT_DIR}/Fig6_Intervention_Sensitivity.png")

# ============================================================
# INTERNAL-CONSISTENCY CHECK (per Papers 4/5 validation standard):
# response must be MONOTONIC - no non-physical reversals
# ============================================================
print("\n  Internal consistency check (monotonicity)...")
monotonic_effect = np.all(np.diff(benefit_map, axis=0) >= -1e-9)   # benefit should not decrease as effect_size increases
monotonic_timing = np.all(np.diff(benefit_map, axis=1) <= 1e-9)    # benefit should not increase as intervention is delayed
print(f"  Benefit increases monotonically with effect size: {monotonic_effect}")
print(f"  Benefit decreases monotonically with delayed intervention: {monotonic_timing}")

early_late_ratio = benefit_map[-1, 0] / benefit_map[-1, -1]

# ============================================================
# COMPACT SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("  COMPACT SUMMARY")
print("=" * 60)
print(f"N_baseline_end = {N_baseline_end:.4f}")
print(f"benefit_earliest_intervention_50pct = {benefit_map[-1,0]:.4f}")
print(f"benefit_latest_intervention_50pct = {benefit_map[-1,-1]:.4f}")
print(f"early_vs_late_benefit_ratio = {early_late_ratio:.4f}")
print(f"monotonic_in_effect_size = {monotonic_effect}")
print(f"monotonic_in_timing = {monotonic_timing}")
print("=" * 60)
print("\n  FRAMING REMINDER: This is a hypothesis-generating in-silico")
print("  analysis. It must NOT be presented as a validated clinical or")
print("  pharmacokinetic prediction in the manuscript.")
print("=" * 60)

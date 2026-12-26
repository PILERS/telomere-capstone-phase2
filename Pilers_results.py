"""
Pilers_results.py
Phase 2 Results Summary — DAT490 Capstone
Pilers Aldo

Run this from inside pilers_eda/ alongside Pilers_eda.py.
It loads the prediction CSVs produced by Pilers_eda.py and
generates the 4 summary figures for the results write-up.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.15)
os.makedirs("figures", exist_ok=True)

# ── Load predictions ──────────────────────────────────────────────────────────
df_a = pd.read_csv("model_a_predictions.csv", low_memory=False)
df_b = pd.read_csv("model_b_predictions.csv", low_memory=False)

# Published Phase 1 metrics (from ElasticNetCV run)
r2_a,  rmse_a  = 0.2013, 0.2319
r2_b,  rmse_b  = 0.1826, 0.2342

race_map = {1: 'Mex. American', 2: 'Other Hispanic',
            3: 'Non-Hisp White', 4: 'Non-Hisp Black', 5: 'Other/Multi'}
df_a['RACE_LABEL'] = df_a['RIDRETH1'].map(race_map)
df_b['RACE_LABEL'] = df_b['RIDRETH1'].map(race_map)

age_bins   = [0, 20, 35, 50, 65, 120]
age_labels = ['<20', '20-34', '35-49', '50-64', '65+']
df_a['AGE_GROUP'] = pd.cut(df_a['RIDAGEYR'], bins=age_bins, labels=age_labels)
df_b['AGE_GROUP'] = pd.cut(df_b['RIDAGEYR'], bins=age_bins, labels=age_labels)

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS FIG 1 — Model Performance Summary Table (bar chart)
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Model A vs. Model B — ElasticNet Performance",
             fontsize=14, fontweight='bold', y=1.02)

labels = ['Model A\n(19 features, n≈44k)', 'Model B\n(9 features, n≈58k)']
colors = ['#1f77b4', '#2ca02c']

axes[0].bar(labels, [r2_a, r2_b], color=colors, width=0.45, edgecolor='white')
axes[0].set_title("R² Score (higher = better)", fontweight='bold')
axes[0].set_ylim(0, 0.30)
for i, v in enumerate([r2_a, r2_b]):
    axes[0].text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=12)
sns.despine(ax=axes[0])

axes[1].bar(labels, [rmse_a, rmse_b], color=colors, width=0.45, edgecolor='white')
axes[1].set_title("RMSE (lower = better)", fontweight='bold')
axes[1].set_ylim(0, 0.30)
for i, v in enumerate([rmse_a, rmse_b]):
    axes[1].text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold', fontsize=12)
sns.despine(ax=axes[1])

plt.tight_layout()
plt.savefig("figures/results_fig1_model_performance.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/results_fig1_model_performance.png")

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS FIG 2 — Predicted Telomere by Age Group (key biological finding)
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
fig.suptitle("Predicted Telomere Length Declines Consistently with Age",
             fontsize=14, fontweight='bold', y=1.02)

for ax, data, label, color in zip(
    axes,
    [df_a, df_b],
    ['Model A (19 features)', 'Model B (9 features)'],
    ['#1f77b4', '#2ca02c']
):
    sns.boxplot(data=data, x='AGE_GROUP', y='PREDICTED_TELO',
                order=age_labels, ax=ax, color=color, linewidth=1.3,
                flierprops=dict(marker='o', markersize=2, alpha=0.2))
    ax.set_title(label, fontweight='bold', fontsize=12)
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Predicted Telomere Length" if ax == axes[0] else "")
    sns.despine(ax=ax)

plt.tight_layout()
plt.savefig("figures/results_fig2_telomere_by_age.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/results_fig2_telomere_by_age.png")

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS FIG 3 — Predicted Telomere by Race/Ethnicity
# ═════════════════════════════════════════════════════════════════════════════
race_order = list(race_map.values())

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
fig.suptitle("Mean Predicted Telomere Length by Race/Ethnicity",
             fontsize=14, fontweight='bold', y=1.02)

for ax, data, label, palette in zip(
    axes,
    [df_a, df_b],
    ['Model A (19 features)', 'Model B (9 features)'],
    ['Blues_d', 'Greens_d']
):
    means = data.groupby('RACE_LABEL')['PREDICTED_TELO'].mean().reindex(race_order)
    bars = ax.bar(range(len(means)), means.values,
                  color=sns.color_palette(palette, len(means)),
                  edgecolor='white', width=0.6)
    ax.set_xticks(range(len(means)))
    ax.set_xticklabels(means.index, rotation=20, ha='right', fontsize=10)
    ax.set_title(label, fontweight='bold', fontsize=12)
    ax.set_ylabel("Mean Predicted Telomere Length" if ax == axes[0] else "")
    ax.set_ylim(0.9, 1.15)
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    sns.despine(ax=ax)

plt.tight_layout()
plt.savefig("figures/results_fig3_telomere_by_race.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/results_fig3_telomere_by_race.png")

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS FIG 4 — Sample Coverage (the Phase 2 story at a glance)
# ═════════════════════════════════════════════════════════════════════════════
stages = ['Telomere Subset\n(Phase 1)', 'Model A\n(19 features)',
          'Model B\n(9 features)', 'Full NHANES_SUPER']
counts = [5801, len(df_a), len(df_b), 134515]
colors_cov = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd']

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(stages, counts, color=colors_cov, width=0.5,
              edgecolor='white', linewidth=1.2)
for bar, n in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1200,
            f'{n:,}', ha='center', va='bottom',
            fontsize=11, fontweight='bold')
ax.set_title("Phase 2 Scale-Up: From 5,801 Training Samples to 58k+ Predictions",
             fontsize=13, fontweight='bold', pad=12)
ax.set_ylabel("Number of Observations")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_ylim(0, 134515 * 1.14)
sns.despine()
plt.tight_layout()
plt.savefig("figures/results_fig4_sample_coverage.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/results_fig4_sample_coverage.png")

print("\nAll results figures saved to figures/")
print("Use these 4 figures in your results write-up:")
print("  results_fig1_model_performance.png")
print("  results_fig2_telomere_by_age.png")
print("  results_fig3_telomere_by_race.png")
print("  results_fig4_sample_coverage.png")

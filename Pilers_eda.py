"""
pilers_eda.py
Phase 2: A/B Inference Models — Exploratory Data Analysis
Pilers Aldo | DAT490 Capstone
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import joblib
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ── Kenzie's sentinel map (Phase 1 cleaning protocol) ────────────────────────
# Applied BEFORE dropna() so only real missing values are removed.
# This is what produces the correct ~5,787 training sample count.
SENTINEL_MAP = {
    'DMDEDUC2': [7.0, 9.0],
    'SMQ020':   [7.0, 8.0, 9.0],
    'DIQ010':   [7.0, 8.0, 9.0],
    'DMDMARTL': [77.0, 99.0],
    'BPXSY1':   [888.0],
    'BPXDI1':   [888.0],
    'LBXGH':    [8888.0],
}

def apply_sentinel_map(df):
    df = df.copy()
    for col, bad_vals in SENTINEL_MAP.items():
        if col in df.columns:
            df[col] = df[col].replace(bad_vals, np.nan)
    return df

# ── Global style ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
os.makedirs("figures", exist_ok=True)

# ── Readable labels for plots ─────────────────────────────────────────────────
FEATURE_LABELS = {
    'RIDAGEYR': 'Age (yrs)',
    'RIAGENDR': 'Gender',
    'RIDRETH1': 'Race/Ethnicity',
    'DMDMARTL': 'Marital Status',
    'DMDHHSIZ': 'Household Size',
    'INDFMPIR': 'Income-to-Poverty Ratio',
    'DMDEDUC2': 'Education Level',
    'BMXBMI':   'BMI',
    'BMXWT':    'Weight (kg)',
    'BMXHT':    'Height (cm)',
    'BMXWAIST': 'Waist Circ. (cm)',
    'BPXSY1':   'Systolic BP',
    'BPXDI1':   'Diastolic BP',
    'BPXPLS':   'Heart Rate (bpm)',
    'SMQ020':   'Smoked 100+ Cigs',
    'DIQ010':   'Diabetes Diagnosis',
    'LBXCRP':   'CRP (Inflammation)',
    'LBXTC':    'Total Cholesterol',
    'LBXGH':    'HbA1c (%)',
    'PREDICTED_TELO': 'Predicted Telomere Length'
}

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOAD DATA & DEFINE FEATURE SETS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 1 — LOADING DATA")
print("="*60)

df = pd.read_csv("pilers_eda/NHANES_SUPER.csv", low_memory=False)
print(f"NHANES_SUPER loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

model_a_cols = [
    'RIDAGEYR', 'RIAGENDR', 'RIDRETH1', 'DMDMARTL', 'DMDHHSIZ',
    'INDFMPIR', 'DMDEDUC2',
    'BMXBMI', 'BMXWT', 'BMXHT', 'BMXWAIST',
    'BPXSY1', 'BPXDI1', 'BPXPLS',
    'SMQ020', 'DIQ010',
    'LBXCRP', 'LBXTC', 'LBXGH'
]

model_b_cols = [
    'RIDAGEYR', 'RIAGENDR', 'RIDRETH1',
    'INDFMPIR', 'DMDEDUC2',
    'BMXBMI',
    'SMQ020', 'DIQ010',
    'BPXSY1'
]

df_clean = apply_sentinel_map(df)
df_a = df_clean[model_a_cols].dropna()
df_b = df_clean[model_b_cols].dropna()

print(f"\nModel A (19 features): {df_a.shape[0]:,} complete rows")
print(f"Model B  (9 features): {df_b.shape[0]:,} complete rows")
print(f"Telomere subset (all NHANES_SUPER rows with TELOMEAN): "
      f"{df[model_a_cols + ['TELOMEAN']].dropna().shape[0]:,} rows")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SAMPLE COVERAGE (the key Phase 2 story)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 2 — SAMPLE COVERAGE ACROSS PHASES")
print("="*60)

telo_n   = df[model_a_cols + ['TELOMEAN']].dropna().shape[0]
model_a_n = df_a.shape[0]
model_b_n = df_b.shape[0]
total_n   = df.shape[0]

coverage = pd.DataFrame({
    'Stage': ['Telomere Subset\n(Phase 1)', 'Model A\n(19 features)',
              'Model B\n(9 features)', 'Full NHANES_SUPER'],
    'N': [telo_n, model_a_n, model_b_n, total_n],
    'Color': ['#d62728', '#1f77b4', '#2ca02c', '#9467bd']
})

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(coverage['Stage'], coverage['N'], color=coverage['Color'],
              width=0.5, edgecolor='white', linewidth=1.2)

for bar, n in zip(bars, coverage['N']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500,
            f'{n:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_title("Sample Coverage: Telomere Subset → Model A → Model B → Full Dataset",
             fontsize=13, fontweight='bold', pad=12)
ax.set_ylabel("Number of Observations")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_ylim(0, total_n * 1.12)
sns.despine()
plt.tight_layout()
plt.savefig("figures/fig1_sample_coverage.png", dpi=150)
plt.show()
print("Saved: figures/fig1_sample_coverage.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — DESCRIPTIVE STATISTICS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 3 — DESCRIPTIVE STATISTICS")
print("="*60)

print("\n--- Model A Descriptive Stats ---")
print(df_a.describe().round(2).to_string())

print("\n--- Model B Descriptive Stats ---")
print(df_b.describe().round(2).to_string())

clip_limits = {
    'BMXBMI': (10, 70), 'INDFMPIR': (0, 5),
    'BPXSY1': (70, 220), 'LBXCRP': (0, 20),
    'LBXGH': (4, 20), 'LBXTC': (100, 400)
}
for col, (lo, hi) in clip_limits.items():
    if col in df_a.columns:
        df_a[col] = df_a[col].clip(lo, hi)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DISTRIBUTIONS OF KEY CONTINUOUS FEATURES
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 4 — FEATURE DISTRIBUTIONS")
print("="*60)

continuous_features = ['RIDAGEYR', 'BMXBMI', 'INDFMPIR', 'BPXSY1', 'LBXCRP', 'LBXGH', 'LBXTC']

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(continuous_features):
    sns.histplot(df_a[col], bins=40, ax=axes[i], color='steelblue',
                 edgecolor='white', linewidth=0.4, kde=True)
    axes[i].set_title(FEATURE_LABELS.get(col, col), fontsize=11, fontweight='bold')
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Count" if i % 4 == 0 else "")

axes[-1].set_visible(False)
fig.suptitle("Distribution of Continuous Features — Model A Dataset",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("figures/fig2_feature_distributions.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig2_feature_distributions.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — MISSINGNESS: WHY MODEL A ≠ MODEL B
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 5 — MISSINGNESS ANALYSIS")
print("="*60)

miss_pct = (df_clean[model_a_cols].isnull().mean() * 100).sort_values(ascending=False)
miss_pct.index = [FEATURE_LABELS.get(c, c) for c in miss_pct.index]

fig, ax = plt.subplots(figsize=(10, 5))
colors = ['#d62728' if v > 70 else '#ff7f0e' if v > 30 else '#1f77b4'
          for v in miss_pct.values]
bars = ax.barh(miss_pct.index[::-1], miss_pct.values[::-1],
               color=colors[::-1], edgecolor='white')

for bar, val in zip(bars, miss_pct.values[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=9)

ax.set_xlabel("% Missing in NHANES_SUPER")
ax.set_title("Feature Missingness — Why Model A and Model B Have Different Sample Sizes",
             fontsize=12, fontweight='bold')
ax.set_xlim(0, 105)
sns.despine()
plt.tight_layout()
plt.savefig("figures/fig3_missingness.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig3_missingness.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — CATEGORICAL FEATURE BREAKDOWNS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 6 — CATEGORICAL DISTRIBUTIONS")
print("="*60)

cat_map = {
    'RIAGENDR':  {1: 'Male', 2: 'Female'},
    'RIDRETH1':  {1: 'Mex. American', 2: 'Other Hispanic', 3: 'Non-Hisp White',
                  4: 'Non-Hisp Black', 5: 'Other/Multi'},
    'DMDEDUC2':  {1: '<9th Grade', 2: '9-11th Grade', 3: 'HS/GED',
                  4: 'Some College', 5: 'College Grad'},
    'SMQ020':    {1: 'Yes (100+ cigs)', 2: 'No'},
    'DIQ010':    {1: 'Yes (Diabetic)', 2: 'No', 3: 'Borderline'}
}

fig, axes = plt.subplots(1, 5, figsize=(18, 5))
for ax, (col, label_map) in zip(axes, cat_map.items()):
    counts = df_a[col].map(label_map).value_counts()
    ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
           startangle=90, textprops={'fontsize': 8},
           colors=sns.color_palette("muted", len(counts)))
    ax.set_title(FEATURE_LABELS.get(col, col), fontsize=10, fontweight='bold')

fig.suptitle("Categorical Feature Distributions — Model A Dataset",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig4_categorical_distributions.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig4_categorical_distributions.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — TRAIN MODELS & PREDICT TELOMERE LENGTH
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 7 — TRAINING MODELS & GENERATING PREDICTIONS")
print("="*60)

def train_and_predict(train_cols, predict_df, label, save_prefix=None):
    # Apply sentinel cleaning before subsetting the telomere training rows
    telo_subset = apply_sentinel_map(df)[train_cols + ['TELOMEAN']].dropna()
    X = telo_subset[train_cols]
    y = telo_subset['TELOMEAN']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 70/30 train-test split per methodology
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42)

    # ElasticNetCV with 5-fold CV to find optimal alpha and l1_ratio
    model = ElasticNetCV(
        l1_ratio=[.1, .5, .7, .9, .95, .99, 1.0],
        n_alphas=100,
        cv=5,
        max_iter=10000,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    r2   = r2_score(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    print(f"\n{label} — Training set: {telo_subset.shape[0]:,} rows")
    print(f"  Optimal alpha:    {model.alpha_:.6f}")
    print(f"  Optimal l1_ratio: {model.l1_ratio_:.2f}")
    print(f"  R2:   {r2:.4f}")
    print(f"  RMSE: {rmse:.4f}")

    # Save model and scaler with joblib for downstream use
    if save_prefix:
        joblib.dump(model,  f"{save_prefix}_elastic_net.pkl")
        joblib.dump(scaler, f"{save_prefix}_scaler.pkl")
        print(f"  Saved: {save_prefix}_elastic_net.pkl / _scaler.pkl")

    pred_scaled = scaler.transform(predict_df[train_cols])
    predictions = model.predict(pred_scaled)
    return predictions, model, scaler, r2, rmse

df_a = df_a.copy()
df_b = df_b.copy()

df_a['PREDICTED_TELO'], model_a, scaler_a, r2_a, rmse_a = train_and_predict(
    model_a_cols, df_a, "Model A (19 features)", save_prefix="telomere_model_a")

df_b['PREDICTED_TELO'], model_b, scaler_b, r2_b, rmse_b = train_and_predict(
    model_b_cols, df_b, "Model B (9 features)", save_prefix="telomere_model_b")

df_a.to_csv("model_a_predictions.csv", index=False)
df_b.to_csv("model_b_predictions.csv", index=False)
print("\nSaved: model_a_predictions.csv, model_b_predictions.csv")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — PREDICTED TELOMERE DISTRIBUTIONS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 8 — PREDICTED TELOMERE DISTRIBUTIONS")
print("="*60)

# Also load the actual telomere values for comparison
telo_actual = df['TELOMEAN'].dropna()

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

axes[0].hist(telo_actual, bins=50, color='#d62728', edgecolor='white', alpha=0.85)
axes[0].set_title(f"Actual Telomere Length\n(Phase 1 subset, n={len(telo_actual):,})",
                  fontweight='bold')
axes[0].set_xlabel("Telomere Length (T/S ratio)")

axes[1].hist(df_a['PREDICTED_TELO'], bins=50, color='#1f77b4', edgecolor='white', alpha=0.85)
axes[1].set_title(f"Model A — Predicted\n(n={len(df_a):,}, R²={r2_a:.3f})",
                  fontweight='bold')
axes[1].set_xlabel("Predicted Telomere Length")

axes[2].hist(df_b['PREDICTED_TELO'], bins=50, color='#2ca02c', edgecolor='white', alpha=0.85)
axes[2].set_title(f"Model B — Predicted\n(n={len(df_b):,}, R²={r2_b:.3f})",
                  fontweight='bold')
axes[2].set_xlabel("Predicted Telomere Length")

for ax in axes:
    ax.set_ylabel("Count")
    sns.despine(ax=ax)

fig.suptitle("Telomere Length: Actual vs. Model A vs. Model B Predictions",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig5_predicted_telo_distributions.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig5_predicted_telo_distributions.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — MODEL PERFORMANCE COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 9 — MODEL PERFORMANCE COMPARISON")
print("="*60)

perf = pd.DataFrame({
    'Model':    ['Model A\n(19 features, ~13k)', 'Model B\n(9 features, ~40-60k)'],
    'R²':       [r2_a, r2_b],
    'RMSE':     [rmse_a, rmse_b],
    'N Predicted': [len(df_a), len(df_b)]
})
print(perf.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].bar(perf['Model'], perf['R²'], color=['#1f77b4', '#2ca02c'],
            width=0.4, edgecolor='white')
axes[0].set_title("R² Score (higher = better)", fontweight='bold')
axes[0].set_ylim(0, max(perf['R²']) * 1.3)
for i, v in enumerate(perf['R²']):
    axes[0].text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

axes[1].bar(perf['Model'], perf['RMSE'], color=['#1f77b4', '#2ca02c'],
            width=0.4, edgecolor='white')
axes[1].set_title("RMSE (lower = better)", fontweight='bold')
axes[1].set_ylim(0, max(perf['RMSE']) * 1.3)
for i, v in enumerate(perf['RMSE']):
    axes[1].text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

for ax in axes:
    sns.despine(ax=ax)

fig.suptitle("Model A vs. Model B — ElasticNet Performance",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig6_model_performance.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig6_model_performance.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — PREDICTED TELOMERE BY AGE GROUP
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 10 — PREDICTED TELOMERE BY AGE GROUP")
print("="*60)

age_bins   = [0, 20, 35, 50, 65, 120]
age_labels = ['<20', '20-34', '35-49', '50-64', '65+']

df_a['AGE_GROUP'] = pd.cut(df_a['RIDAGEYR'], bins=age_bins, labels=age_labels)
df_b['AGE_GROUP'] = pd.cut(df_b['RIDAGEYR'], bins=age_bins, labels=age_labels)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

for ax, data, label, color in zip(
    axes,
    [df_a, df_b],
    ['Model A (19 features)', 'Model B (9 features)'],
    ['#1f77b4', '#2ca02c']
):
    order = age_labels
    sns.boxplot(data=data, x='AGE_GROUP', y='PREDICTED_TELO',
                order=order, ax=ax, color=color, linewidth=1.2,
                flierprops=dict(marker='o', markersize=2, alpha=0.3))
    ax.set_title(label, fontweight='bold')
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Predicted Telomere Length" if ax == axes[0] else "")
    sns.despine(ax=ax)

fig.suptitle("Predicted Telomere Length by Age Group — Model A vs. Model B",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig7_telomere_by_age.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig7_telomere_by_age.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11 — PREDICTED TELOMERE BY RACE/ETHNICITY
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 11 — PREDICTED TELOMERE BY RACE/ETHNICITY")
print("="*60)

race_map = {1: 'Mex. American', 2: 'Other Hispanic',
            3: 'Non-Hisp White', 4: 'Non-Hisp Black', 5: 'Other/Multi'}

df_a['RACE_LABEL'] = df_a['RIDRETH1'].map(race_map)
df_b['RACE_LABEL'] = df_b['RIDRETH1'].map(race_map)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
race_order = list(race_map.values())

for ax, data, label, palette in zip(
    axes,
    [df_a, df_b],
    ['Model A (19 features)', 'Model B (9 features)'],
    ['Blues_d', 'Greens_d']
):
    sns.barplot(data=data, x='RACE_LABEL', y='PREDICTED_TELO',
                order=race_order, ax=ax, palette=palette, errorbar='sd')
    ax.set_title(label, fontweight='bold')
    ax.set_xlabel("")
    ax.set_ylabel("Mean Predicted Telomere Length" if ax == axes[0] else "")
    ax.tick_params(axis='x', rotation=25)
    sns.despine(ax=ax)

fig.suptitle("Mean Predicted Telomere Length by Race/Ethnicity",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig8_telomere_by_race.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig8_telomere_by_race.png")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 12 — CORRELATION HEATMAP (Model A features)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 12 — CORRELATION HEATMAP")
print("="*60)

corr_cols = ['RIDAGEYR', 'BMXBMI', 'INDFMPIR', 'BPXSY1',
             'LBXCRP', 'LBXTC', 'LBXGH', 'BMXWAIST', 'BPXDI1', 'BPXPLS']
corr_data = df_a[corr_cols + ['PREDICTED_TELO']].copy()
corr_data.columns = [FEATURE_LABELS.get(c, c) for c in corr_data.columns]

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_data.corr(), dtype=bool))
sns.heatmap(corr_data.corr(), mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, linewidths=0.5,
            annot_kws={'size': 8}, ax=ax)
ax.set_title("Correlation Heatmap — Model A Continuous Features + Predicted Telomere",
             fontsize=12, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig("figures/fig9_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig9_correlation_heatmap.png")

df_a = df_a[df_a['INDFMPIR'] >= 0]
df_b = df_b[df_b['INDFMPIR'] >= 0]

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 13 — PREDICTED TELOMERE vs. INCOME-TO-POVERTY RATIO
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SECTION 13 — TELOMERE vs. INCOME RATIO")
print("="*60)

# Filter sentinel values from both models before plotting
df_a_pir = df_a[df_a['INDFMPIR'].between(0, 5)].copy()
df_b_pir = df_b[df_b['INDFMPIR'].between(0, 5)].copy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, data, label, color in zip(
    axes,
    [df_a_pir, df_b_pir],
    ['Model A', 'Model B'],
    ['#1f77b4', '#2ca02c']
):
    data = data.copy()
    data['PIR_BIN'] = pd.cut(data['INDFMPIR'], bins=5)
    grouped = data.groupby('PIR_BIN', observed=True)['PREDICTED_TELO'].mean().reset_index()
    ax.bar(range(len(grouped)), grouped['PREDICTED_TELO'],
           color=color, edgecolor='white', width=0.6)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([str(b) for b in grouped['PIR_BIN']], rotation=30, ha='right', fontsize=8)
    ax.set_title(f"{label} — Mean Predicted Telomere\nby Income-to-Poverty Ratio Bin",
                 fontweight='bold')
    ax.set_xlabel("Income-to-Poverty Ratio (binned)")
    ax.set_ylabel("Mean Predicted Telomere" if ax == axes[0] else "")
    sns.despine(ax=ax)

fig.suptitle("Socioeconomic Gradient in Predicted Telomere Length",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/fig10_telomere_by_income.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: figures/fig10_telomere_by_income.png")

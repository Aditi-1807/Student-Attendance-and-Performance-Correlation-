# ============================================================
#  AI-Based Student Attendance & Performance Correlation
#  ML Subject Mini Project  |  Model: Random Forest Classifier
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ── Dark theme styling ────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#333",
    "grid.linestyle":   "--",
    "grid.alpha":       0.4,
    "font.family":      "DejaVu Sans",
})
PALETTE = ["#7b2ff7", "#f72f7b", "#2ff7c8", "#f7c12f", "#2f8ef7"]
PERF_COLORS = {"High": "#2ff7c8", "Medium": "#f7c12f", "Low": "#f72f7b"}

# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 1 – Load & Explore Data                           ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "="*55)
print("  AI-Based Student Attendance & Performance Correlation")
print("="*55)

df = pd.read_csv("StudentPerformanceFactors.csv")
print(f"\n✅ Dataset loaded  →  {df.shape[0]} students, {df.shape[1]} features")
print(df[["Hours_Studied", "Attendance", "Exam_Score"]].describe().round(2))

# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 2 – Feature Engineering                           ║
# ╚══════════════════════════════════════════════════════════╝
def classify_performance(score):
    if score >= 75:   return "High"
    elif score >= 60: return "Medium"
    else:             return "Low"

df["Performance"] = df["Exam_Score"].apply(classify_performance)
print(f"\n📊 Performance Distribution:\n{df['Performance'].value_counts().to_string()}")

# Encode categoricals (Motivation_Level excluded from features)
le = LabelEncoder()
cat_cols = df.select_dtypes(include="object").columns.tolist()
cat_cols.remove("Performance")

df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df_enc[col])
df_enc["Performance_enc"] = le.fit_transform(df_enc["Performance"])

# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 3 – Train / Test Split & Random Forest Model      ║
# ╚══════════════════════════════════════════════════════════╝
FEATURES = ["Attendance", "Hours_Studied", "Previous_Scores",
            "Sleep_Hours", "Tutoring_Sessions",
            "Parental_Involvement", "Access_to_Resources"]


X = df_enc[FEATURES]
y = df_enc["Performance_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, max_depth=8,
                               random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred  = model.predict(X_test)
acc     = accuracy_score(y_test, y_pred)

print(f"\n🎯 Model: Random Forest Classifier")
print(f"   Accuracy : {acc*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["High", "Low", "Medium"]))

# ╔══════════════════════════════════════════════════════════╗
# ║  PLOT 1 – Attendance vs Exam Score (Scatter)            ║
# ╚══════════════════════════════════════════════════════════╝
fig, ax = plt.subplots(figsize=(9, 6))
for label, grp in df.groupby("Performance"):
    ax.scatter(grp["Attendance"], grp["Exam_Score"],
               c=PERF_COLORS[label], alpha=0.55, s=25,
               label=label, edgecolors="none")
ax.set_xlabel("Attendance (%)", fontsize=12)
ax.set_ylabel("Exam Score",     fontsize=12)
ax.set_title("Attendance vs Exam Score\n(Color = Performance Category)",
             fontsize=13, fontweight="bold", pad=14)
ax.legend(title="Performance", framealpha=0.2, facecolor="#111")
ax.grid(True)
plt.tight_layout()
plt.savefig("plot1_attendance_vs_score.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("\n✅ Plot 1 saved  →  plot1_attendance_vs_score.png")

# ╔══════════════════════════════════════════════════════════╗
# ║  PLOT 2 – Feature Importance (Horizontal Bar)           ║
# ╚══════════════════════════════════════════════════════════╝
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(importances.index, importances.values,
               color=PALETTE * 2, edgecolor="none", height=0.6)
for bar, val in zip(bars, importances.values):
    ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9, color="#e0e0e0")
ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Feature Importance — Which factors affect performance most?",
             fontsize=13, fontweight="bold", pad=14)
ax.grid(axis="x")
plt.tight_layout()
plt.savefig("plot2_feature_importance.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("✅ Plot 2 saved  →  plot2_feature_importance.png")

# ╔══════════════════════════════════════════════════════════╗
# ║  PLOT 3 – Confusion Matrix Heatmap (seaborn)            ║
# ╚══════════════════════════════════════════════════════════╝
cm_labels = ["High", "Low", "Medium"]
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu",
            xticklabels=cm_labels, yticklabels=cm_labels,
            linewidths=0.5, linecolor="#222",
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax, cbar_kws={"shrink": 0.8})
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
ax.set_title(f"Confusion Matrix  (Accuracy = {acc*100:.1f}%)",
             fontsize=13, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig("plot3_confusion_matrix.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("✅ Plot 3 saved  →  plot3_confusion_matrix.png")

# ╔══════════════════════════════════════════════════════════╗
# ║  PLOT 4 – Attendance Distribution by Performance Group  ║
# ╚══════════════════════════════════════════════════════════╝
fig, ax = plt.subplots(figsize=(9, 6))
for label, color in PERF_COLORS.items():
    subset = df[df["Performance"] == label]["Attendance"]
    ax.hist(subset, bins=20, alpha=0.65, color=color,
            label=f"{label} ({len(subset)})", edgecolor="#111")
ax.set_xlabel("Attendance (%)",       fontsize=12)
ax.set_ylabel("Number of Students",   fontsize=12)
ax.set_title("Attendance Distribution by Performance Group",
             fontsize=13, fontweight="bold", pad=14)
ax.legend(title="Performance", framealpha=0.2, facecolor="#111")
ax.grid(True)
plt.tight_layout()
plt.savefig("plot4_attendance_distribution.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("✅ Plot 4 saved  →  plot4_attendance_distribution.png")

# ╔══════════════════════════════════════════════════════════╗
# ║  PLOT 5 – Correlation Heatmap (seaborn)                 ║
# ╚══════════════════════════════════════════════════════════╝
corr_cols = FEATURES + ["Exam_Score"]
corr = df_enc[corr_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # show full matrix
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.4, linecolor="#1a1a2e",
            annot_kws={"size": 9},
            ax=ax, cbar_kws={"shrink": 0.8},
            vmin=-1, vmax=1)
ax.set_title("Feature Correlation Heatmap",
             fontsize=13, fontweight="bold", pad=14)
plt.xticks(rotation=35, ha="right", fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.savefig("plot5_correlation_heatmap.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("✅ Plot 5 saved  →  plot5_correlation_heatmap.png")

# ╔══════════════════════════════════════════════════════════╗
# ║  STEP 4 – Sample Prediction Demo                        ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "="*55)
print("  🤖  LIVE PREDICTION DEMO")
print("="*55)

sample_students = pd.DataFrame({
    "Attendance":          [95, 55, 78],
    "Hours_Studied":       [30, 10, 20],
    "Previous_Scores":     [85, 45, 65],
    "Sleep_Hours":         [8,  5,  7],
    "Tutoring_Sessions":   [4,  0,  2],
    "Parental_Involvement":[2,  0,  1],
    "Access_to_Resources": [2,  0,  1],
})

preds = model.predict(sample_students)
label_map = {0: "HIGH 🟢", 1: "LOW 🔴", 2: "MEDIUM 🟡"}

for i, p in enumerate(preds):
    print(f"\n  Student {i+1}:")
    print(f"    Attendance={sample_students['Attendance'][i]}%  |  "
          f"Study Hrs={sample_students['Hours_Studied'][i]}  |  "
          f"Prev Score={sample_students['Previous_Scores'][i]}")
    print(f"    ➜  Predicted Performance : {label_map[p]}")

print("\n" + "="*55)
print("  ✅  Project Complete! All 5 plots saved.")
print("="*55 + "\n")

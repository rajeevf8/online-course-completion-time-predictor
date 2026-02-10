"""
===============================================================================
Online Course Completion Time Predictor
===============================================================================
Domain  : EdTech (Education Technology)
Goal    : Predict how many weeks a student will take to complete an online course
ML Type : Regression (output is continuous — weeks)

Dataset : Kaggle - Student Course Completion Prediction Dataset
          (nisargpatel344/student-course-completion-prediction-dataset)
===============================================================================
"""

# ─────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# ─────────────────────────────────────────────
# 2. LOAD DATA
# ─────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "Course_Completion_Prediction.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("  ONLINE COURSE COMPLETION TIME PREDICTOR")
print("=" * 60)

print("\n[1/7] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING — Create Target Variable
# ─────────────────────────────────────────────
print("\n[2/7] Feature engineering...")

# --- 3a. Encode categorical features as numbers ---
# Course Level → Difficulty score
difficulty_map = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
df["Module_Difficulty"] = df["Course_Level"].map(difficulty_map)

# Internet Connection Quality
internet_map = {"Low": 1, "Medium": 2, "High": 3}
df["Internet_Quality_Num"] = df["Internet_Connection_Quality"].map(internet_map)

# Learning Pace (derived from session frequency × session duration)
# Higher value = faster learner
daily_study_minutes = df["Login_Frequency"] * df["Average_Session_Duration_Min"]
df["Daily_Study_Hours"] = daily_study_minutes / 60.0

# Learning Pace category based on quantiles
df["Learning_Pace"] = pd.qcut(
    df["Daily_Study_Hours"], q=3, labels=["Slow", "Medium", "Fast"]
)
pace_map = {"Slow": 1, "Medium": 2, "Fast": 3}
df["Learning_Pace_Num"] = df["Learning_Pace"].map(pace_map)

# --- 3b. Create TARGET: Estimated Completion Time in Weeks ---
# Logic: Course_Duration_Days is the planned duration.
# Actual completion time depends on student's progress pace.
# If a student has done X% in Y days → total estimated days = Y * (100/X)
# Then convert to weeks.
# We also factor in study intensity to make the target more realistic.

# Base factor: how pace affects completion
pace_factor = df["Daily_Study_Hours"].clip(lower=0.5)           # avoid division by 0
progress = df["Progress_Percentage"].clip(lower=5)               # avoid extreme values

# Estimated total days to 100% completion based on current pace
estimated_total_days = df["Course_Duration_Days"] * (100.0 / progress)

# Adjust by study intensity (students studying more hours finish faster)
intensity_adjustment = 1.0 / (1.0 + np.log1p(pace_factor) * 0.3)

# Final target: Estimated Completion Time in Weeks
df["Completion_Weeks"] = (estimated_total_days * intensity_adjustment) / 7.0

# Clip to reasonable range (1 to 52 weeks)
df["Completion_Weeks"] = df["Completion_Weeks"].clip(lower=1, upper=52)
df["Completion_Weeks"] = df["Completion_Weeks"].round(1)

print(f"  Target variable 'Completion_Weeks' created.")
print(f"  Min: {df['Completion_Weeks'].min()} weeks | "
      f"Max: {df['Completion_Weeks'].max()} weeks | "
      f"Mean: {df['Completion_Weeks'].mean():.1f} weeks")

# ─────────────────────────────────────────────
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n[3/7] Generating EDA visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Exploratory Data Analysis — Course Completion Time Predictor", fontsize=16, fontweight="bold")

# 4a. Distribution of target variable
sns.histplot(df["Completion_Weeks"], bins=40, kde=True, color="royalblue", ax=axes[0, 0])
axes[0, 0].set_title("Distribution of Completion Time (Weeks)")
axes[0, 0].set_xlabel("Weeks")

# 4b. Daily Study Hours vs Completion Weeks
sns.scatterplot(x="Daily_Study_Hours", y="Completion_Weeks", data=df.sample(2000, random_state=42),
                alpha=0.4, color="coral", ax=axes[0, 1])
axes[0, 1].set_title("Daily Study Hours vs Completion Weeks")

# 4c. Module Difficulty vs Completion Weeks
sns.boxplot(x="Module_Difficulty", y="Completion_Weeks", data=df,
            palette="Set2", ax=axes[0, 2])
axes[0, 2].set_title("Module Difficulty vs Completion Weeks")
axes[0, 2].set_xticklabels(["Beginner", "Intermediate", "Advanced"])

# 4d. Quiz Score vs Completion Weeks
sns.scatterplot(x="Quiz_Score_Avg", y="Completion_Weeks", data=df.sample(2000, random_state=42),
                alpha=0.4, color="green", ax=axes[1, 0])
axes[1, 0].set_title("Quiz Score vs Completion Weeks")

# 4e. Learning Pace vs Completion Weeks
sns.boxplot(x="Learning_Pace", y="Completion_Weeks", data=df,
            order=["Slow", "Medium", "Fast"], palette="coolwarm", ax=axes[1, 1])
axes[1, 1].set_title("Learning Pace vs Completion Weeks")

# 4f. Correlation heatmap of key features
key_cols = ["Daily_Study_Hours", "Module_Difficulty", "Quiz_Score_Avg",
            "Learning_Pace_Num", "Progress_Percentage", "Video_Completion_Rate",
            "Completion_Weeks"]
corr = df[key_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, ax=axes[1, 2], cbar_kws={"shrink": 0.8})
axes[1, 2].set_title("Correlation Heatmap")

plt.tight_layout(rect=[0, 0, 1, 0.95])
eda_path = os.path.join(OUTPUT_DIR, "eda_plots.png")
plt.savefig(eda_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  EDA plots saved → {eda_path}")

# ─────────────────────────────────────────────
# 5. PREPARE DATA FOR MODELING
# ─────────────────────────────────────────────
print("\n[4/7] Preparing data for modeling...")

# Select features matching the problem statement
FEATURES = [
    "Daily_Study_Hours",           # Daily Study Time
    "Module_Difficulty",           # Module Difficulty (1=Easy, 2=Medium, 3=Hard)
    "Quiz_Score_Avg",              # Quiz Performance
    "Learning_Pace_Num",           # Learning Pace (1=Slow, 2=Medium, 3=Fast)
    "Video_Completion_Rate",       # Video engagement
    "Progress_Percentage",         # Current progress
    "Course_Duration_Days",        # Course length
    "Assignments_Submitted",       # Assignment engagement
    "Discussion_Participation",    # Discussion activity
    "Internet_Quality_Num",        # Internet quality
]
TARGET = "Completion_Weeks"

X = df[FEATURES]
y = df[TARGET]

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  Training set  : {X_train.shape[0]:,} samples")
print(f"  Testing set   : {X_test.shape[0]:,} samples")
print(f"  Features used : {len(FEATURES)}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 6. TRAIN REGRESSION MODELS
# ─────────────────────────────────────────────
print("\n[5/7] Training regression models...")

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting Regressor": GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
    ),
}

results = {}

for name, model in models.items():
    print(f"\n  Training: {name}...")

    # Use scaled data for Linear Regression, raw for tree-based
    if "Linear" in name:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2")
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "CV_R2_mean": cv_scores.mean(),
        "CV_R2_std": cv_scores.std(),
    }

    print(f"    MAE  : {mae:.2f} weeks")
    print(f"    RMSE : {rmse:.2f} weeks")
    print(f"    R²   : {r2:.4f}")
    print(f"    CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─────────────────────────────────────────────
# 7. EVALUATE & COMPARE MODELS
# ─────────────────────────────────────────────
print("\n[6/7] Evaluating and comparing models...")

# 7a. Comparison table
print("\n  ┌" + "─" * 60 + "┐")
print(f"  │ {'Model':<32} {'MAE':>7} {'RMSE':>7} {'R²':>7}  │")
print("  ├" + "─" * 60 + "┤")
for name, res in results.items():
    print(f"  │ {name:<32} {res['MAE']:>7.2f} {res['RMSE']:>7.2f} {res['R2']:>7.4f}  │")
print("  └" + "─" * 60 + "┘")

# 7b. Find best model
best_name = max(results, key=lambda k: results[k]["R2"])
best_result = results[best_name]
print(f"\n  ★ Best Model: {best_name} (R² = {best_result['R2']:.4f})")

# 7c. Model comparison plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Comparison — Actual vs Predicted", fontsize=14, fontweight="bold")

colors = ["#3498db", "#2ecc71", "#e74c3c"]
for idx, (name, res) in enumerate(results.items()):
    axes[idx].scatter(y_test, res["y_pred"], alpha=0.15, s=8, color=colors[idx])
    axes[idx].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                   "k--", linewidth=1.5, label="Perfect Prediction")
    axes[idx].set_title(f"{name}\nR² = {res['R2']:.4f} | MAE = {res['MAE']:.2f}")
    axes[idx].set_xlabel("Actual (weeks)")
    axes[idx].set_ylabel("Predicted (weeks)")
    axes[idx].legend()

plt.tight_layout(rect=[0, 0, 1, 0.93])
comparison_path = os.path.join(OUTPUT_DIR, "model_comparison.png")
plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Model comparison plots saved → {comparison_path}")

# 7d. Feature Importance (from best tree-based model)
if "Linear" not in best_name:
    importances = best_result["model"].feature_importances_
else:
    importances = np.abs(best_result["model"].coef_)

feat_imp = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": importances
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feat_imp["Feature"], feat_imp["Importance"], color="teal")
ax.set_title(f"Feature Importance — {best_name}", fontsize=14)
ax.set_xlabel("Importance")
plt.tight_layout()
feat_path = os.path.join(OUTPUT_DIR, "feature_importance.png")
plt.savefig(feat_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Feature importance plot saved → {feat_path}")

# 7e. Residual plot
fig, ax = plt.subplots(figsize=(10, 5))
residuals = y_test - best_result["y_pred"]
ax.scatter(best_result["y_pred"], residuals, alpha=0.1, s=5, color="purple")
ax.axhline(y=0, color="black", linestyle="--")
ax.set_title(f"Residual Plot — {best_name}")
ax.set_xlabel("Predicted (weeks)")
ax.set_ylabel("Residual (Actual - Predicted)")
plt.tight_layout()
residual_path = os.path.join(OUTPUT_DIR, "residual_plot.png")
plt.savefig(residual_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Residual plot saved → {residual_path}")

# ─────────────────────────────────────────────
# 8. SAVE BEST MODEL
# ─────────────────────────────────────────────
print("\n[7/7] Saving best model and artifacts...")

model_path = os.path.join(MODEL_DIR, "best_model.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
meta_path = os.path.join(MODEL_DIR, "model_metadata.pkl")

joblib.dump(best_result["model"], model_path)
joblib.dump(scaler, scaler_path)
joblib.dump({
    "model_name": best_name,
    "features": FEATURES,
    "r2_score": best_result["R2"],
    "mae": best_result["MAE"],
    "rmse": best_result["RMSE"],
    "uses_scaler": "Linear" in best_name,
}, meta_path)

print(f"  Model saved   → {model_path}")
print(f"  Scaler saved  → {scaler_path}")
print(f"  Metadata saved → {meta_path}")

# ─────────────────────────────────────────────
# 9. PREDICTION DEMO
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  PREDICTION DEMO")
print("=" * 60)

sample_students = pd.DataFrame({
    "Daily_Study_Hours": [1.0, 3.0, 6.0],
    "Module_Difficulty": [1, 2, 3],
    "Quiz_Score_Avg": [55.0, 75.0, 90.0],
    "Learning_Pace_Num": [1, 2, 3],
    "Video_Completion_Rate": [40.0, 65.0, 85.0],
    "Progress_Percentage": [30.0, 55.0, 80.0],
    "Course_Duration_Days": [45, 60, 90],
    "Assignments_Submitted": [3, 5, 8],
    "Discussion_Participation": [1, 3, 5],
    "Internet_Quality_Num": [1, 2, 3],
}, index=["Slow Learner", "Average Learner", "Fast Learner"])

if "Linear" in best_name:
    predictions = best_result["model"].predict(scaler.transform(sample_students))
else:
    predictions = best_result["model"].predict(sample_students)

print(f"\n  Using model: {best_name}\n")
for i, (idx, row) in enumerate(sample_students.iterrows()):
    print(f"  Student: {idx}")
    print(f"    Study Hours/Day : {row['Daily_Study_Hours']}")
    print(f"    Difficulty      : {['', 'Beginner', 'Intermediate', 'Advanced'][int(row['Module_Difficulty'])]}")
    print(f"    Quiz Score      : {row['Quiz_Score_Avg']}%")
    print(f"    Learning Pace   : {['', 'Slow', 'Medium', 'Fast'][int(row['Learning_Pace_Num'])]}")
    print(f"    ➜ Predicted Completion: {predictions[i]:.1f} weeks\n")

print("=" * 60)
print("  PROJECT COMPLETE ✓")
print(f"  Check '{OUTPUT_DIR}' for visualizations")
print(f"  Check '{MODEL_DIR}' for saved model")
print("=" * 60)

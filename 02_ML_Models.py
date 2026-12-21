# Run this file from inside the 'scripts' folder (paths use ../data).
# In VS Code each '# %%' block is a cell: click 'Run Cell', or run the whole file.


# %% [markdown]
# # Phase 4 — Intelligence Part (Machine Learning)
# ## Customer Churn Prediction — Classification
#
# **Techniques compared:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting  
# **Input:** `../data/telco_churn_cleaned.csv` (created by `01_EDA.ipynb`)
#
# **Contents**
# 1. Setup & data preparation
# 2. Train / test split & preprocessing
# 3. Training the models
# 4. Evaluation & comparison of metrics
# 5. Cross-validation
# 6. Hyperparameter tuning of the best model
# 7. Feature importance
# 8. Answers to the analysis questions
# 9. Business recommendations
# 10. Export predictions for Power BI

# %% [markdown]
# ## 1. Setup & data preparation

# %%
import warnings
warnings.filterwarnings("ignore")
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, classification_report)

sns.set_theme(style="whitegrid", palette="Set2")
RANDOM_STATE = 42
CLEAN_PATH = "../data/telco_churn_cleaned.csv"
FIG_DIR = "../reports/figures"
RES_DIR = "../results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

df = pd.read_csv(CLEAN_PATH)
print("Shape:", df.shape)
df.head()

# %%
# Target and features
TARGET = "ChurnFlag"

# Columns not used as features:
#  - customerID: identifier
#  - Churn: text version of the target (would leak the answer)
#  - TenureGroup, ChargeSegment, AddOnCount: engineered from other columns (kept for the dashboard only)
drop_cols = ["customerID", "Churn", "TenureGroup", "ChargeSegment", "AddOnCount", TARGET]

X = df.drop(columns=drop_cols)
y = df[TARGET]

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

print("Numeric features   :", num_cols)
print("Categorical features:", len(cat_cols))
print("\nTarget balance:\n", y.value_counts(normalize=True).round(3))

# %% [markdown]
# ## 2. Train / test split & preprocessing

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Churn rate train: %.3f | test: %.3f" % (y_train.mean(), y_test.mean()))

# Scale numeric features, one-hot encode categorical ones.
# The preprocessor is inside a Pipeline so it is fitted ONLY on training data (no data leakage).
def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
    ])

# %% [markdown]
# `stratify=y` keeps the same churn proportion in the train and test sets.  
# Because the target is imbalanced (~27% churn), we use `class_weight="balanced"` where the algorithm supports it, so the model pays more attention to the minority (churn) class.

# %% [markdown]
# ## 3. Training the models

# %%
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                    random_state=RANDOM_STATE),
}

pipes = {name: Pipeline([("prep", make_preprocessor()), ("model", m)]) for name, m in models.items()}

for name, pipe in pipes.items():
    pipe.fit(X_train, y_train)
    print("Trained:", name)

# %% [markdown]
# ## 4. Evaluation & comparison of metrics

# %%
rows = []
for name, pipe in pipes.items():
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-score": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })

results = pd.DataFrame(rows).set_index("Model").round(3)
results.sort_values("ROC-AUC", ascending=False, inplace=True)
results.to_csv(f"{RES_DIR}/model_comparison.csv")
results

# %%
# Visual comparison of all metrics
ax = results.plot(kind="bar", figsize=(11, 5), edgecolor="black", width=0.8)
ax.set_ylim(0, 1)
ax.set_title("Model comparison on the test set")
ax.set_ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/model_comparison.png", dpi=150)
plt.show()

# %%
# Confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, pipe) in zip(axes, pipes.items()):
    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, display_labels=["Stay", "Churn"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/confusion_matrices.png", dpi=150)
plt.show()

# %%
# ROC curves
plt.figure(figsize=(7, 6))
for name, pipe in pipes.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curves")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/roc_curves.png", dpi=150)
plt.show()

# %% [markdown]
# ### How to read the metrics (churn = positive class)
# | Metric | Meaning for this project |
# |--------|--------------------------|
# | **Accuracy** | % of all customers classified correctly. Misleading here because of the 73/27 imbalance. |
# | **Precision** | Of the customers we flagged as "will churn", how many really churned. Low precision = wasted retention offers. |
# | **Recall** | Of the customers who really churned, how many we caught. Low recall = lost customers we never warned about. |
# | **F1-score** | Balance between precision and recall. |
# | **ROC-AUC** | How well the model ranks churners above non-churners, regardless of threshold. |
#
# For retention campaigns, **Recall** is usually the priority: missing a churner costs more than sending an offer to a loyal customer.

# %% [markdown]
# ## 5. Cross-validation (robustness check)

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

cv_rows = []
for name, pipe in pipes.items():
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    row = {"Model": name}
    for s in scoring:
        row[f"{s} (mean)"] = scores[f"test_{s}"].mean()
        if s == "roc_auc":
            row["roc_auc (std)"] = scores[f"test_{s}"].std()
    cv_rows.append(row)

cv_results = pd.DataFrame(cv_rows).set_index("Model").round(3)
cv_results.to_csv(f"{RES_DIR}/cross_validation_results.csv")
cv_results

# %% [markdown]
# Cross-validation gives a more reliable estimate than a single split. A small standard deviation means the model is stable.

# %% [markdown]
# ## 6. Hyperparameter tuning of the best model

# %%
best_name = results["ROC-AUC"].idxmax()
print("Best model on the test set (by ROC-AUC):", best_name)

param_grids = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [3, 5, 7, 10], "model__min_samples_leaf": [10, 30, 60]},
    "Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [6, 10, 14],
                      "model__min_samples_leaf": [3, 5, 10]},
    "Gradient Boosting": {"model__n_estimators": [100, 200, 300], "model__learning_rate": [0.03, 0.05, 0.1],
                          "model__max_depth": [2, 3, 4]},
}

grid = GridSearchCV(pipes[best_name], param_grids[best_name], scoring="roc_auc", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Best CV ROC-AUC: %.3f" % grid.best_score_)

tuned = grid.best_estimator_
pred_t = tuned.predict(X_test)
proba_t = tuned.predict_proba(X_test)[:, 1]
print("\nTuned model on the test set:")
print(classification_report(y_test, pred_t, target_names=["Stay", "Churn"]))
print("ROC-AUC: %.3f" % roc_auc_score(y_test, proba_t))

# %% [markdown]
# ### Choosing the decision threshold

# %%
# The default threshold is 0.5. For churn we may prefer to catch more churners (higher recall).
thr_rows = []
for t in np.arange(0.2, 0.71, 0.05):
    p = (proba_t >= t).astype(int)
    thr_rows.append({"Threshold": round(t, 2),
                     "Precision": precision_score(y_test, p),
                     "Recall": recall_score(y_test, p),
                     "F1": f1_score(y_test, p)})
thr_df = pd.DataFrame(thr_rows).set_index("Threshold").round(3)
thr_df.to_csv(f"{RES_DIR}/threshold_analysis.csv")
thr_df.plot(figsize=(8, 4.5), marker="o")
plt.title("Precision / Recall / F1 vs decision threshold")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/threshold_analysis.png", dpi=150)
plt.show()
thr_df

# %% [markdown]
# Lowering the threshold increases Recall but lowers Precision. The business should pick the point that matches the cost of a retention offer vs the cost of losing a customer.

# %% [markdown]
# ## 7. Feature importance

# %%
prep = tuned.named_steps["prep"]
final_model = tuned.named_steps["model"]
feature_names = prep.get_feature_names_out()

if hasattr(final_model, "feature_importances_"):
    importance = final_model.feature_importances_
    label = "Importance"
else:  # logistic regression -> absolute coefficients
    importance = np.abs(final_model.coef_[0])
    label = "|Coefficient|"

fi = (pd.DataFrame({"Feature": feature_names, label: importance})
      .sort_values(label, ascending=False).reset_index(drop=True))
fi["Feature"] = fi["Feature"].str.replace("num__", "").str.replace("cat__", "")
fi.to_csv(f"{RES_DIR}/feature_importance.csv", index=False)

plt.figure(figsize=(8, 6))
sns.barplot(data=fi.head(15), y="Feature", x=label, color="#66c2a5", edgecolor="black")
plt.title(f"Top 15 features — {best_name}")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150)
plt.show()
fi.head(10)

# %% [markdown]
# ## 8. Answers to the analysis questions

# %% [markdown]
# The questions come from `01_EDA.ipynb`. The EDA described the patterns; the models now **confirm** them quantitatively.
#
# | # | Analysis question | Answer from EDA | Confirmation from the models |
# |---|-------------------|-----------------|------------------------------|
# | Q1 | Overall churn rate / balance? | ~26-27% churn, imbalanced | We used `class_weight="balanced"` and judged models by Recall, F1 and ROC-AUC, not accuracy only |
# | Q2 | Does contract type matter? | Month-to-month churns far more | `Contract_*` features rank among the top features (see chart above) |
# | Q3 | Are new customers riskier? | Churn is highest in the first year | `tenure` is one of the most important features |
# | Q4 | Do higher charges increase churn? | Churners pay more per month | `MonthlyCharges` / `TotalCharges` appear in the top features |
# | Q5 | Which internet / payment type is riskiest? | Fiber optic and electronic check | `InternetService_*` and `PaymentMethod_*` carry importance |
# | Q6 | Do add-on services reduce churn? | Tech Support and Online Security protect | `TechSupport`, `OnlineSecurity` appear in the importance ranking |
# | Q7 | Do demographics matter? | Seniors and people without partner/dependents churn more, gender does not | `gender` ranks at the bottom of the importance list |
# | Q8 | Paperless billing? | Higher churn | Weak direct signal, likely linked to payment method and contract |
#
# > After running the notebook, check the `Top features` table above and adjust the last column wording if your ranking differs slightly.
#
# **Which ML technique is best?**  
# Compare the table in section 4 and the cross-validation table in section 5. Typically on this dataset the models reach ROC-AUC around 0.83-0.85, and Logistic Regression is surprisingly competitive with ensemble models because the relationships are mostly simple. Choose the final model by **Recall / F1 / ROC-AUC** and state your choice in the documentation.

# %% [markdown]
# ## 9. Business recommendations

# %% [markdown]
# 1. **Move customers to longer contracts.** Offer discounts or bonuses to month-to-month customers who switch to 1-2 year plans.
# 2. **Protect the first year.** Welcome calls, onboarding offers and a check-in at months 3, 6 and 9.
# 3. **Investigate fiber-optic service.** High churn on the premium product suggests price or quality issues.
# 4. **Push automatic payments.** Offer a small incentive to leave electronic-check payment.
# 5. **Bundle Tech Support and Online Security** into packages or trial them for free for at-risk customers.
# 6. **Use the model to rank customers by churn probability** and target the High-risk group first with retention offers.

# %% [markdown]
# ## 10. Export predictions for Power BI

# %%
# Out-of-fold churn probabilities for EVERY customer (each prediction comes from a model that did not see that customer),
# so the dashboard does not show over-optimistic predictions.
oof_proba = cross_val_predict(grid.best_estimator_, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

pbi = df.copy()
pbi["ChurnProbability"] = oof_proba.round(4)
pbi["RiskSegment"] = pd.cut(pbi["ChurnProbability"], bins=[-0.01, 0.30, 0.60, 1.01],
                            labels=["Low", "Medium", "High"])
pbi["PredictedChurn"] = np.where(pbi["ChurnProbability"] >= 0.5, "Yes", "No")

pbi.to_csv("../data/powerbi_dataset.csv", index=False)
print("Saved ../data/powerbi_dataset.csv | shape:", pbi.shape)
print(pbi["RiskSegment"].value_counts())
pbi[["customerID", "Churn", "ChurnProbability", "RiskSegment"]].head()

# %% [markdown]
# `powerbi_dataset.csv` contains all cleaned columns **plus** `ChurnProbability`, `RiskSegment` and `PredictedChurn`. Load this file in Power BI (see `powerbi/POWERBI_GUIDE.md`).
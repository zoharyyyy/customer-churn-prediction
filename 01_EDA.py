# Run this file from inside the 'scripts' folder (paths use ../data).
# In VS Code each '# %%' block is a cell: click 'Run Cell', or run the whole file.


# %% [markdown]
# # Phase 2 — Exploratory Data Analysis (EDA)
# ## Customer Churn Prediction for a Telecom Company
#
# **Dataset:** IBM Telco Customer Churn (Kaggle: `blastchar/telco-customer-churn`)  
# **Goal of this notebook:** explore and clean the data, answer the analysis questions, and export a clean dataset for the ML phase (Phase 4) and Power BI (Phase 3).
#
# **Contents**
# 1. Imports & loading
# 2. Data exploration
# 3. Data cleaning
# 4. Analysis questions (with visualizations and comments)
# 5. Correlation analysis
# 6. Export cleaned data

# %% [markdown]
# ## 1. Imports & loading

# %%
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.titleweight"] = "bold"

DATA_PATH = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_PATH = "../data/telco_churn_cleaned.csv"
FIG_DIR = "../reports/figures"

import os
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df.head()

# %% [markdown]
# ## 2. Data exploration

# %%
print("Shape (rows, columns):", df.shape)
df.info()

# %%
# Summary statistics for numeric columns
df.describe()

# %%
# Summary of categorical columns
df.describe(include="object").T

# %%
print("Missing values per column:")
print(df.isna().sum()[df.isna().sum() > 0] if df.isna().any().any() else "No explicit NaN values")

print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate customerIDs:", df["customerID"].duplicated().sum())

# %%
# Hidden problem: TotalCharges is stored as text because some values are blank strings
blank_total = df["TotalCharges"].astype(str).str.strip() == ""
print("Blank TotalCharges rows:", blank_total.sum())
df.loc[blank_total, ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]

# %%
# Unique values of each categorical column
for col in df.select_dtypes(include="object").columns.drop(["customerID", "TotalCharges"]):
    print(f"{col:18s} -> {df[col].unique().tolist()}")

# %% [markdown]
# **Exploration comments**
# - Each row is one customer; `customerID` is unique, so there are no duplicate customers.
# - `TotalCharges` is read as text because a few rows contain blank values. These rows have `tenure = 0`, meaning they are brand-new customers who have not been billed yet.
# - Several service columns contain three values (`Yes`, `No`, `No internet service` / `No phone service`). The third value means the same as `No`, so we will merge them during cleaning.
# - `SeniorCitizen` is coded 0/1 while all other binary columns are `Yes`/`No`; we will make it consistent.

# %% [markdown]
# ## 3. Data cleaning

# %%
df_clean = df.copy()

# 1) Fix TotalCharges: convert to numeric. Blank = new customer with tenure 0 -> no charges yet -> 0
df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
mask_new = df_clean["TotalCharges"].isna() & (df_clean["tenure"] == 0)
df_clean.loc[mask_new, "TotalCharges"] = 0
print("Remaining NaN in TotalCharges:", df_clean["TotalCharges"].isna().sum())

# 2) Merge 'No internet service' / 'No phone service' into 'No'
for col in df_clean.select_dtypes(include="object").columns:
    df_clean[col] = df_clean[col].replace({"No internet service": "No", "No phone service": "No"})

# 3) Make SeniorCitizen consistent with the other binary columns
df_clean["SeniorCitizen"] = df_clean["SeniorCitizen"].map({0: "No", 1: "Yes"})

# 4) Numeric target for calculations (Churn Yes/No is kept for readable charts)
df_clean["ChurnFlag"] = (df_clean["Churn"] == "Yes").astype(int)

# 5) Strip whitespace from text columns (safety)
for col in df_clean.select_dtypes(include="object").columns:
    df_clean[col] = df_clean[col].str.strip()

print("Cleaning steps 1-5 done. Shape:", df_clean.shape)

# %%
# Feature engineering (used for analysis and the dashboard)

# Tenure groups
df_clean["TenureGroup"] = pd.cut(
    df_clean["tenure"],
    bins=[-1, 12, 24, 48, 60, 72],
    labels=["0-12 months", "13-24 months", "25-48 months", "49-60 months", "61-72 months"],
)

# Monthly charge segments (terciles)
df_clean["ChargeSegment"] = pd.qcut(
    df_clean["MonthlyCharges"], q=3, labels=["Low", "Medium", "High"]
)

# Number of add-on services each customer has
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
df_clean["AddOnCount"] = (df_clean[addons] == "Yes").sum(axis=1)

df_clean[["tenure", "TenureGroup", "MonthlyCharges", "ChargeSegment", "AddOnCount", "Churn"]].head()

# %%
# Outlier check on numeric columns (IQR rule)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, num_cols):
    sns.boxplot(y=df_clean[col], ax=ax, color="#8da0cb")
    ax.set_title(col)
plt.tight_layout()
plt.show()

for col in num_cols:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df_clean[col] < q1 - 1.5 * iqr) | (df_clean[col] > q3 + 1.5 * iqr)).sum()
    print(f"{col:15s} outliers (IQR rule): {n_out}")

# %% [markdown]
# **Cleaning comments**
# - The outlier check should show no (or almost no) outliers. The values are real billing amounts and tenure in months, so we **keep all rows**.
# - No customers were deleted: the blank `TotalCharges` rows were filled with 0 because those customers have not been billed yet.
# - New columns created: `ChurnFlag`, `TenureGroup`, `ChargeSegment`, `AddOnCount`.

# %%
print("Final shape:", df_clean.shape)
print("Missing values:", df_clean.isna().sum().sum())
df_clean.dtypes

# %% [markdown]
# ## 4. Analysis questions

# %%
# Helper: churn rate (%) per category, with labels on the bars
def churn_rate_plot(col, order=None, rot=0, fname=None, color="#66c2a5"):
    rate = df_clean.groupby(col, observed=True)["ChurnFlag"].mean().mul(100)
    if order is not None:
        rate = rate.reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rate.plot(kind="bar", ax=ax, color=color, edgecolor="black")
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=2)
    ax.axhline(df_clean["ChurnFlag"].mean() * 100, color="red", ls="--", label="Overall churn rate")
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel(col)
    ax.set_title(f"Churn rate by {col}")
    ax.legend()
    plt.xticks(rotation=rot)
    plt.tight_layout()
    if fname:
        plt.savefig(f"{FIG_DIR}/{fname}.png", dpi=150)
    plt.show()
    return rate.round(1)

# %% [markdown]
# ### Q1. What is the overall churn rate, and is the dataset balanced?

# %%
counts = df_clean["Churn"].value_counts()
pct = df_clean["Churn"].value_counts(normalize=True).mul(100).round(1)
print(pd.DataFrame({"customers": counts, "percent": pct}))

fig, ax = plt.subplots(figsize=(5, 5))
ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
       colors=["#66c2a5", "#fc8d62"], wedgeprops={"edgecolor": "white"})
ax.set_title("Customer churn distribution")
plt.savefig(f"{FIG_DIR}/q1_churn_distribution.png", dpi=150)
plt.show()

# %% [markdown]
# **Comment:** Roughly one customer in four churned (about 26-27%). The target is **imbalanced** (about 73% stayed vs 27% left), so accuracy alone is misleading in Phase 4: a model that always predicts "No churn" would already reach ~73% accuracy. We will focus on **Recall, Precision, F1 and ROC-AUC**.

# %% [markdown]
# ### Q2. Does the contract type affect churn?

# %%
churn_rate_plot("Contract", order=["Month-to-month", "One year", "Two year"], fname="q2_contract")

# %% [markdown]
# **Comment:** This is typically the strongest single driver. Month-to-month customers churn at roughly 40%+, while one-year and two-year contracts churn far less (around 11% and 3%). Customers on flexible contracts have no commitment, so they can leave at any time.  
# **Business action:** offer discounts or perks to move month-to-month customers to longer contracts.

# %% [markdown]
# ### Q3. Are new customers more likely to churn? (tenure)

# %%
order = ["0-12 months", "13-24 months", "25-48 months", "49-60 months", "61-72 months"]
churn_rate_plot("TenureGroup", order=order, rot=20, fname="q3_tenure_group")

plt.figure(figsize=(8, 4.5))
sns.histplot(data=df_clean, x="tenure", hue="Churn", kde=True, element="step", bins=36)
plt.title("Tenure distribution by churn")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/q3_tenure_hist.png", dpi=150)
plt.show()

print(df_clean.groupby("Churn")["tenure"].agg(["mean", "median"]).round(1))

# %% [markdown]
# **Comment:** Churn is highest in the **first year** (often around 45-50%) and drops steadily as customers stay longer. Churned customers have a much lower median tenure than loyal ones.  
# **Business action:** focus onboarding and retention campaigns on the first 12 months.

# %% [markdown]
# ### Q4. Do higher monthly charges lead to more churn?

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(data=df_clean, x="Churn", y="MonthlyCharges", ax=axes[0])
axes[0].set_title("Monthly charges by churn")
sns.histplot(data=df_clean, x="MonthlyCharges", hue="Churn", kde=True, element="step", ax=axes[1])
axes[1].set_title("Monthly charges distribution")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/q4_monthly_charges.png", dpi=150)
plt.show()

print(df_clean.groupby("Churn")["MonthlyCharges"].agg(["mean", "median"]).round(2))
churn_rate_plot("ChargeSegment", order=["Low", "Medium", "High"], fname="q4_charge_segment")

# %% [markdown]
# **Comment:** Churned customers pay more per month on average (about 74 vs 61), and the High charge segment churns the most. Higher bills increase price sensitivity, especially for customers with fiber-optic internet and no commitment.

# %% [markdown]
# ### Q5. Which internet service and payment method have the highest churn?

# %%
churn_rate_plot("InternetService", order=["DSL", "Fiber optic", "No"], fname="q5_internet")
churn_rate_plot("PaymentMethod", rot=15, fname="q5_payment")

# %% [markdown]
# **Comment:**
# - **Fiber optic** customers churn about twice as much as DSL customers (around 42% vs 19%), even though fiber is the premium service. This may point to price, reliability or service-quality problems.
# - **Electronic check** users churn the most (around 45%), while customers paying by automatic methods (bank transfer / credit card) churn far less.  
# **Business action:** investigate fiber service quality and encourage automatic payment.

# %% [markdown]
# ### Q6. Do add-on services (Tech Support, Online Security, ...) reduce churn?

# %%
services = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]
internet_users = df_clean[df_clean["InternetService"] != "No"]

rates = {s: internet_users.groupby(s)["ChurnFlag"].mean().mul(100) for s in services}
rates_df = pd.DataFrame(rates).T[["No", "Yes"]].round(1)
rates_df.columns = ["Without service (%)", "With service (%)"]
print(rates_df)

rates_df.plot(kind="bar", figsize=(9, 4.5), color=["#fc8d62", "#66c2a5"], edgecolor="black")
plt.ylabel("Churn rate (%)")
plt.title("Churn rate with vs without each add-on (internet customers)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/q6_addon_services.png", dpi=150)
plt.show()

churn_rate_plot("AddOnCount", fname="q6_addon_count")

# %% [markdown]
# **Comment:** Customers with **Online Security** and **Tech Support** churn dramatically less (roughly 15% vs 42%). Streaming services show almost no protective effect. Protection and support services appear to make customers feel supported and more attached.  
# **Business action:** bundle security/support services into packages or offer them free for a trial period.

# %% [markdown]
# ### Q7. Do demographics matter? (senior citizens, partner, dependents)

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, col in zip(axes, ["gender", "SeniorCitizen", "Partner", "Dependents"]):
    rate = df_clean.groupby(col)["ChurnFlag"].mean().mul(100)
    rate.plot(kind="bar", ax=ax, color="#8da0cb", edgecolor="black")
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=2)
    ax.set_title(col)
    ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/q7_demographics.png", dpi=150)
plt.show()

# %% [markdown]
# **Comment:** Gender has essentially **no effect**. Senior citizens churn noticeably more (around 42% vs 24%), and customers **without a partner or dependents** churn more than those with them. Families seem more stable and less likely to switch providers.

# %% [markdown]
# ### Q8. Does paperless billing relate to churn?

# %%
churn_rate_plot("PaperlessBilling", fname="q8_paperless")

# %% [markdown]
# **Comment:** Paperless-billing customers churn more (around 34% vs 16%). This is likely related to other factors (electronic check payment, month-to-month contracts, more digital-savvy customers who switch easily) rather than being a direct cause.

# %% [markdown]
# ## 5. Correlation analysis

# %%
corr_cols = ["ChurnFlag", "tenure", "MonthlyCharges", "TotalCharges", "AddOnCount"]
plt.figure(figsize=(6.5, 5))
sns.heatmap(df_clean[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation matrix (numeric features)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=150)
plt.show()

# %% [markdown]
# **Comment:** `tenure` has a clear **negative** correlation with churn (longer tenure, less churn). `MonthlyCharges` has a weak positive correlation. `tenure` and `TotalCharges` are strongly correlated with each other (TotalCharges is roughly tenure x monthly charge), which is something to keep in mind for linear models.

# %% [markdown]
# ## 6. Export cleaned data

# %%
df_clean.to_csv(CLEAN_PATH, index=False)
print("Saved:", CLEAN_PATH, "| shape:", df_clean.shape)

# %% [markdown]
# ### Summary of EDA findings
# | # | Finding | Main driver |
# |---|---------|-------------|
# | 1 | ~26-27% churn, imbalanced target | Use Recall / F1 / ROC-AUC |
# | 2 | Month-to-month contracts churn the most | Contract |
# | 3 | First-year customers churn the most | Tenure |
# | 4 | Higher monthly charges, higher churn | MonthlyCharges |
# | 5 | Fiber optic and electronic check churn most | InternetService, PaymentMethod |
# | 6 | Tech Support and Online Security protect against churn | Add-on services |
# | 7 | Seniors and people without partner/dependents churn more; gender is irrelevant | Demographics |
#
# **Next:** Phase 3 (Power BI dashboard) and Phase 4 (`02_ML_Models.ipynb`).
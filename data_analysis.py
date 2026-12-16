import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 1) Load the data ==========
# The Titanic dataset is built into Seaborn (needs internet the first time)
df = sns.load_dataset("titanic")

# ========== 2) Explore the data ==========
print(df.head())          # first 5 rows
print(df.shape)           # (rows, columns)
print(df.info())          # column types
print(df.isnull().sum())  # missing values per column

# ========== 3) Clean the data ==========
# Keep only the columns we need
df = df[["survived", "pclass", "sex", "age", "fare"]].copy()

# "age" has missing values, so fill them with the median
df["age"] = df["age"].fillna(df["age"].median())

# ========== 4) Analyze the data ==========
# survived: 1 = survived, 0 = died, so the mean * 100 = survival rate
print("Overall survival rate:", round(df["survived"].mean() * 100, 1), "%")

print("\nSurvival rate by sex (%):")
print(df.groupby("sex")["survived"].mean() * 100)

print("\nSurvival rate by class (%):")
print(df.groupby("pclass")["survived"].mean() * 100)

# ========== 5) Visualize ==========
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.barplot(data=df, x="sex", y="survived", ax=axes[0])
axes[0].set_title("Survival Rate by Sex")

sns.barplot(data=df, x="pclass", y="survived", ax=axes[1])
axes[1].set_title("Survival Rate by Class")

sns.histplot(data=df, x="age", bins=20, ax=axes[2])
axes[2].set_title("Age Distribution")

plt.tight_layout()
plt.savefig("titanic_dashboard.png")
plt.show()

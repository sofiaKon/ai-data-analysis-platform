
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "titanic" / "train.csv"
OUTPUT_DIR = ROOT / "reports" / "titanic" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA_PATH)
output_path = OUTPUT_DIR / "titanic_eda.png"

print("\n=== DATASET SHAPE ===")
print(df.shape)

print("\n=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== STATISTICAL SUMMARY ===")
print(df.describe(include="all"))

print("\n=== SURVIVAL DISTRIBUTION ===")
print(df["Survived"].value_counts())

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

df["Survived"].value_counts().sort_index().plot(
    kind="bar", ax=axes[0, 0], title="Survival Distribution"
)
axes[0, 0].set_xticks([0, 1], ["Not Survived", "Survived"])
axes[0, 0].set_xlabel("Survival Status")

pd.crosstab(df["Sex"], df["Survived"]).plot(
    kind="bar", ax=axes[0, 1], title="Survival by Sex"
)
axes[0, 1].set_xlabel("Sex")
axes[0, 1].legend(["Not Survived", "Survived"])

df["Age"].hist(bins=25, ax=axes[1, 0])
axes[1, 0].set_title("Age Distribution")
axes[1, 0].set_xlabel("Age")

pd.crosstab(df["Pclass"], df["Survived"]).plot(
    kind="bar", ax=axes[1, 1], title="Survival by Passenger Class"
)
axes[1, 1].set_xlabel("Passenger Class")
axes[1, 1].legend(["Not Survived", "Survived"])

plt.tight_layout()


plt.savefig(output_path, dpi=150)
plt.show()

print(f"\nEDA figure saved: {output_path}")

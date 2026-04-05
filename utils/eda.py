import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def run_eda(df: pd.DataFrame, save=True):
    print("\n=== Dataset Overview ===")
    print(f"Shape: {df.shape}")
    print(df.dtypes)
    print("\nMisconception distribution:")
    print(df["misconception"].value_counts())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Misconception frequency
    ax = axes[0, 0]
    counts = df["misconception"].value_counts()
    ax.barh(counts.index, counts.values, color="#4472C4")
    ax.set_title("Misconception Frequency")
    ax.set_xlabel("Count")

    # 2. Subject distribution
    ax = axes[0, 1]
    df["subject"].value_counts().plot(kind="pie", ax=ax, autopct="%1.1f%%",
                                       colors=sns.color_palette("pastel"))
    ax.set_title("Subject Distribution")
    ax.set_ylabel("")

    # 3. Misconception by subject heatmap
    ax = axes[1, 0]
    pivot = df.groupby(["subject", "misconception"]).size().unstack(fill_value=0)
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0)
    sns.heatmap(pivot_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Misconception Rate by Subject")

    # 4. Difficulty vs misconception
    ax = axes[1, 1]
    diff_pivot = df.groupby(["difficulty", "misconception"]).size().unstack(fill_value=0)
    diff_pivot.plot(kind="bar", ax=ax, stacked=True, colormap="tab10")
    ax.set_title("Misconceptions by Difficulty")
    ax.legend(loc="upper right", fontsize=7)
    ax.tick_params(axis="x", rotation=0)

    plt.suptitle("Student Math Misunderstandings — EDA", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig("eda_plots.png", dpi=150)
        print("Saved eda_plots.png")
    plt.show()

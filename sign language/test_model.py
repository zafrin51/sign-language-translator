"""
STEP 4: MODEL TESTING (Accuracy + Confusion Matrix)
====================================================
Evaluate the trained model and save a confusion matrix plot.

Run:
    python test_model.py

Output:
    Terminal — accuracy and classification report
    confusion_matrix.png — visualization
"""

import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config


def main():
    if not os.path.exists(config.MODEL_PATH):
        print(f"[ERROR] Model not found: {config.MODEL_PATH}")
        print("Run 'python train_model.py' first.")
        return

    if not os.path.exists(config.DATASET_PATH):
        print(f"[ERROR] Dataset not found: {config.DATASET_PATH}")
        return

    print("=" * 60)
    print("MODEL TESTING & EVALUATION")
    print("=" * 60)

    with open(config.MODEL_PATH, "rb") as f:
        model_dict = pickle.load(f)
    model = model_dict["model"]

    with open(config.DATASET_PATH, "rb") as f:
        data_dict = pickle.load(f)

    data = np.asarray(data_dict["data"])
    labels = np.asarray(data_dict["labels"])

    _, x_test, _, y_test = train_test_split(
        data,
        labels,
        test_size=config.TEST_SIZE,
        shuffle=True,
        stratify=labels,
        random_state=config.RANDOM_STATE,
    )

    print(f"Test set size: {len(x_test)}")

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f"OVERALL ACCURACY: {accuracy * 100:.2f}%")
    print(f"{'='*60}\n")

    unique_labels = sorted(np.unique(labels), key=lambda x: int(x))
    target_names = [config.get_sign_name(lbl) for lbl in unique_labels]

    print("Per-class Performance:")
    print("-" * 60)
    print(
        classification_report(
            y_test,
            y_pred,
            labels=unique_labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar_kws={"label": "Count"},
    )
    plt.title(f"Confusion Matrix (Accuracy: {accuracy*100:.2f}%)", fontsize=14)
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n[SAVED] Confusion matrix: confusion_matrix.png")

    print("\nLive Sample Predictions (first 10):")
    print("-" * 60)
    for i in range(min(10, len(x_test))):
        true_label = y_test[i]
        pred_label = y_pred[i]
        true_name = config.get_sign_name(true_label)
        pred_name = config.get_sign_name(pred_label)
        match = "OK" if true_label == pred_label else "WRONG"
        print(f"[{match:5}] True: {true_name:15} | Predicted: {pred_name}")

    print("\n" + "=" * 60)
    print("TESTING COMPLETE!")
    print("=" * 60)
    print("\nNext step: python real_time.py")


if __name__ == "__main__":
    main()

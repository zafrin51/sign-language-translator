"""
STEP 3: MODEL TRAINING
======================
Train a Random Forest classifier on extracted features.

Run:
    python train_model.py

Output:
    model.pickle — serialized trained model.
    Accuracy and classification report printed in the terminal.
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import config


def main():
    if not os.path.exists(config.DATASET_PATH):
        print(f"[ERROR] Dataset not found: {config.DATASET_PATH}")
        print("Run 'python create_dataset.py' first.")
        return

    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    with open(config.DATASET_PATH, "rb") as f:
        data_dict = pickle.load(f)

    data = np.asarray(data_dict["data"])
    labels = np.asarray(data_dict["labels"])

    print(f"Dataset loaded: {data.shape[0]} samples, {data.shape[1]} features")

    unique_labels, counts = np.unique(labels, return_counts=True)
    print("\nSamples per class:")
    for lbl, cnt in zip(unique_labels, counts):
        sign_name = config.get_sign_name(lbl)
        print(f"  Class {lbl} ({sign_name}): {cnt} samples")

    if len(unique_labels) < 2:
        print("\n[ERROR] Need at least 2 classes to train!")
        return

    if min(counts) < 2:
        print("\n[ERROR] Need at least 2 samples per class!")
        return

    print("\n" + "-" * 60)
    print("Train-Test Split (80% train, 20% test)")
    print("-" * 60)

    x_train, x_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=config.TEST_SIZE,
        shuffle=True,
        stratify=labels,
        random_state=config.RANDOM_STATE,
    )

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples:  {len(x_test)}")

    print("\n" + "-" * 60)
    print("Training Random Forest Classifier...")
    print("-" * 60)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTraining complete!")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\n" + "-" * 60)
    print("Detailed Classification Report:")
    print("-" * 60)

    target_names = [config.get_sign_name(lbl) for lbl in sorted(unique_labels, key=lambda x: int(x))]
    print(
        classification_report(
            y_test,
            y_pred,
            labels=sorted(unique_labels, key=lambda x: int(x)),
            target_names=target_names,
            zero_division=0,
        )
    )

    with open(config.MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "classes": list(unique_labels)}, f)

    print("=" * 60)
    print("MODEL SAVED!")
    print("=" * 60)
    print(f"Saved to: {config.MODEL_PATH}")
    print("\nNext steps:")
    print("  - Test detailed accuracy: python test_model.py")
    print("  - Run real-time detection: python real_time.py")


if __name__ == "__main__":
    main()

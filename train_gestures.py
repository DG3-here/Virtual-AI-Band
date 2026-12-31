"""Train the gesture MLP from data/gestures.csv and export it for the app.

    python train_gestures.py

Evaluation is GroupKFold over recording *segments*: frames from one continuous recording are almost
identical, so a random split would leak and report inflated accuracy. Here the test fold is always
whole recordings the model has never seen.
"""
import csv
import datetime
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

from gesture_model import MODEL_PATH, augment_features

CSV_PATH = Path(__file__).parent / "data" / "gestures.csv"
REPORT_PATH = Path(__file__).parent / "assets" / "gesture_report.md"
HIDDEN = (64, 32)


def make_mlp(seed=0):
    return MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu", alpha=1e-3, max_iter=400, random_state=seed)


def load(path=CSV_PATH):
    labels, groups, feats = [], [], []
    with open(path) as f:
        for row in csv.reader(f):
            labels.append(row[0]); groups.append(int(row[1])); feats.append([float(v) for v in row[2:]])
    return np.array(feats, np.float32), np.array(labels), np.array(groups)


def cross_validate(X, y, groups, seed=0, folds=5):
    rng = np.random.default_rng(seed)
    n = min(folds, len(set(groups)))
    y_true, y_pred = [], []
    for tr, te in GroupKFold(n_splits=n).split(X, y, groups):
        Xa = augment_features(X[tr], rng)
        ya = np.tile(y[tr], len(Xa) // len(tr))
        model = make_mlp(seed).fit(Xa, ya)
        y_true += list(y[te]); y_pred += list(model.predict(X[te]))
    return np.array(y_true), np.array(y_pred), n


def export(model, classes, path, cv_accuracy):
    arrays = {"n_layers": len(model.coefs_), "classes": np.array(classes), "cv_accuracy": cv_accuracy}
    for i, (W, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **arrays)


def main():
    if not CSV_PATH.exists():
        raise SystemExit("No data yet. Run:  python collect_gestures.py")
    X, y, groups = load()
    counts = Counter(y)
    segs = {c: len(set(groups[y == c])) for c in counts}
    print("samples:", dict(counts), "| recording segments:", segs)
    if len(counts) < 2:
        raise SystemExit("Need at least 2 different poses recorded.")
    if len(set(groups)) < 3:
        raise SystemExit("Record each pose in at least 2 separate bursts so evaluation can hold recordings out.")

    y_true, y_pred, n = cross_validate(X, y, groups)
    classes = sorted(counts)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    lines = [f"# Gesture model report", f"_Generated {datetime.date.today()}_", "",
             f"- Samples: {len(X)} ({dict(counts)}), recording segments: {len(set(groups))}",
             f"- Model: MLP {X.shape[1]} -> {' -> '.join(map(str, HIDDEN))} -> {len(classes)} (ReLU, softmax)",
             f"- Evaluation: {n}-fold GroupKFold over recording segments (held-out recordings)",
             f"- **Accuracy: {acc:.1%}**", "", "| class | precision | recall | F1 |", "|---|---|---|---|"]
    lines += [f"| {c} | {p[i]:.2f} | {r[i]:.2f} | {f1[i]:.2f} |" for i, c in enumerate(classes)]
    lines += ["", "Confusion matrix (rows = true, cols = predicted):", "", "| | " + " | ".join(classes) + " |",
              "|---|" + "---|" * len(classes)]
    lines += [f"| **{c}** | " + " | ".join(map(str, cm[i])) + " |" for i, c in enumerate(classes)]
    report = "\n".join(lines)
    print("\n" + report)

    rng = np.random.default_rng(1)
    Xa = augment_features(X, rng)
    final = make_mlp(1).fit(Xa, np.tile(y, len(Xa) // len(X)))
    export(final, list(final.classes_), MODEL_PATH, acc)
    REPORT_PATH.write_text(report + "\n")
    print(f"\nModel saved -> {MODEL_PATH}\nReport saved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()

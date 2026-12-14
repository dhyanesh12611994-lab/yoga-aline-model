import mediapipe
import glob, os
import joblib




"""
train_model.py  -  trains the Random Forest pose classifier.

What it does (in simple words):
 1. Loads the Kaggle angle table (yoga_features.csv).
 2. Removes duplicate images (same angles twice), including test images
    that are copies of training images (this is called "data leakage").
 3. Adds your own webcam recordings from collected_data/*.csv, if any
    (for example the "other" class, tadasana, utkatasana).
 4. Trains a Random Forest and prints accuracy, a confusion matrix and
    the most useful features.
 5. Saves pose_model.joblib and report charts (PNG) for your report.
"""
import glob, os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from features import make_invariant, FEATURE_COLS

CSV_FILE = "yoga_features.csv"
COLLECTED_DIR = "collected_data"
RAW_COLS = ["l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
            "l_knee", "r_knee", "torso_lean", "hip_tilt",
            "vis_l_knee", "vis_r_knee", "vis_l_ankle", "vis_r_ankle",
            "vis_l_hip", "vis_r_hip"]

# ---------- 1. Load Kaggle data and remove duplicates ----------
df = pd.read_csv(CSV_FILE)
n_before = len(df)
df["_key"] = df[RAW_COLS].round(4).astype(str).agg("|".join, axis=1)

train_keys = set(df[df.split == "train"]["_key"])
df = df[~((df.split == "test") & df["_key"].isin(train_keys))]     # test copies of train
df = df.drop_duplicates(subset=["split", "_key"])                  # repeats inside a split
df = df.drop(columns="_key")
print(f"Kaggle rows: {n_before} -> {len(df)} after removing duplicates")

# ---------- 2. Add your own webcam recordings (optional) ----------
frames = [df]
for path in sorted(glob.glob(os.path.join(COLLECTED_DIR, "*.csv"))):
    c = pd.read_csv(path)
    if c.empty:
        continue
    c = c.sort_values(["session", "frame"]).reset_index(drop=True)
    # Last 25% of each recording goes to the test set. Frames next to each
    # other look almost the same, so we split by time, not randomly.
    cut = int(len(c) * 0.75)
    c["split"] = ["train"] * cut + ["test"] * (len(c) - cut)
    c["label"] = np.where(c["pose_name"] == "tree", "tree", "not_tree")
    print(f"Added {len(c)} webcam rows from {os.path.basename(path)}")
    frames.append(c[RAW_COLS + ["split", "pose_name", "label"]])
df = pd.concat(frames, ignore_index=True)

print("\nRows per pose and split:")
print(df.groupby(["pose_name", "split"]).size().unstack(fill_value=0))

# ---------- 3. Left/right-invariant features ----------
X_all = pd.DataFrame([make_invariant(r) for _, r in df.iterrows()])[FEATURE_COLS]
train = (df.split == "train").values
test = (df.split == "test").values


def run(target, title, save_prefix):
    print(f"\n===== {title} =====")
    y = df[target]
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=42, n_jobs=-1)
    model.fit(X_all[train], y[train])
    pred = model.predict(X_all[test])

    print("Accuracy:", round(accuracy_score(y[test], pred), 3))
    print(classification_report(y[test], pred, digits=3, zero_division=0))

    labels = sorted(y.unique())
    cm = confusion_matrix(y[test], pred, labels=labels)
    print("Confusion matrix (rows = true, columns = predicted):")
    print(labels)
    print(cm)

    imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nMost useful features:")
    print(imp.head(6).round(3))

    save_charts(cm, labels, imp, title, save_prefix)
    return model


def save_charts(cm, labels, imp, title, prefix):
    """Saves a confusion-matrix PNG and a feature-importance PNG (needs matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping charts. Run: python -m pip install matplotlib)")
        return
    os.makedirs("charts", exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - {title}")
    fig.tight_layout(); fig.savefig(f"charts/confusion_{prefix}.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    imp.sort_values().plot.barh(ax=ax, color="#2a7ab0")
    ax.set_xlabel("Importance"); ax.set_title(f"Feature importance - {title}")
    fig.tight_layout(); fig.savefig(f"charts/importance_{prefix}.png", dpi=150); plt.close(fig)
    print(f"Saved charts/confusion_{prefix}.png and charts/importance_{prefix}.png")


run("label", "Tree vs Not-tree", "tree_vs_not")
multi_model = run("pose_name", "All poses", "all_poses")

joblib.dump(multi_model, "pose_model.joblib")
print("\nSaved pose_model.joblib  (classes:", list(multi_model.classes_), ")")

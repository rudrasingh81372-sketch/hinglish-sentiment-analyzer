"""Word vs. character n-grams for Hinglish sentiment classification."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = ["negative", "neutral", "positive"]
REVISION = "205f0391fc1f10320ec3c10708eaa27e88db04c7"
FILES = {
    "train.txt": ("train_14k_split_conll.txt", "9b1118ad0a3e46a909e0e380bfa289b8fc748f4e7fca24871129e3a22dd36b80"),
    "dev.txt": ("dev_3k_split_conll.txt", "e4dc583ed95e892669527b864aac01b86d990aee59d5fdc91a5e615e0f5f00a0"),
    "test.txt": ("Hindi_test_unalbelled_conll_updated.txt", "3bfb1c33d2429db79e33a3eab0823e2c3597eada2afbbed5070468c8f4262fcd"),
    "test_labels.txt": ("test_labels_hinglish.txt", "6ce8340f8c8b20e81cccb40265ebfcde00b4de0423651a0d7ebdd5a75fc884ed"),
}
# Original illustrative phrases, not examples copied from the dataset.
DEMO = [
    ("Movie ka ending bahut mast tha!", "positive"),
    ("Yaar service bilkul achhi nahi thi", "negative"),
    ("Kal class nine baje start hogi", "neutral"),
    ("Great, phir se pura plan cancel ho gaya", "negative"),
    ("Phone theek hai, price thoda zyada hai", "neutral"),
    ("Mujhe ye feature bohot pasand aaya", "positive"),
]


def normalize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"(?<!\w)@\s*[\w_]+(?:\s+_\s*[\w_]+)*", " user ", text)
    # Preserve negation, expressive punctuation, emojis and spelling variation.
    return " ".join(text.split())


def download(data_dir=DATA):
    data_dir.mkdir(parents=True, exist_ok=True)
    for local, (remote, sha) in FILES.items():
        dest = data_dir / local
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
            continue
        url = f"https://huggingface.co/datasets/RTT1/SentiMix/resolve/{REVISION}/{remote}"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {remote}")
        dest.write_bytes(payload)
        print("Verified:", local)


def parse_conll(path, labels_by_id=None):
    rows, tokens = [], []
    uid = label = None

    def flush():
        if uid is None:
            return
        if label not in LABELS:
            raise ValueError(f"Missing or unknown label for record {uid}")
        text = normalize(" ".join(tokens))
        if text:
            rows.append((uid, text, label))

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if parts[0] == "meta":
            flush()
            uid, tokens = parts[1], []
            label = parts[2].strip().lower() if len(parts) >= 3 else labels_by_id[uid]
        elif uid is not None:
            tokens.append(parts[0])
    flush()
    return rows


def filtered(rows, blocked):
    """Keep one example per normalized text, excluding train/test overlap."""
    seen = set(blocked)
    kept = []
    for uid, text, label in rows:
        if text not in seen:
            kept.append((uid, text, label))
            seen.add(text)
    return kept, seen


def load_splits(data_dir):
    with (data_dir / "test_labels.txt").open(encoding="utf-8-sig", newline="") as f:
        test_labels = {r["Uid"]: r["Sentiment"].strip().lower() for r in csv.DictReader(f)}
    raw = {
        "train": parse_conll(data_dir / "train.txt"),
        "dev": parse_conll(data_dir / "dev.txt"),
        "test": parse_conll(data_dir / "test.txt", test_labels),
    }
    seen, clean = set(), {}
    for name in ("train", "dev", "test"):
        clean[name], seen = filtered(raw[name], seen)
    counts = {name: {"raw": len(raw[name]), "kept": len(clean[name])} for name in raw}
    return clean, counts


def xy(rows):
    return [r[1] for r in rows], [r[2] for r in rows]


def models():
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "word": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                             token_pattern=r"(?u)\b\w+\b"),
                              LinearSVC(random_state=42)),
        "character": make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                                  min_df=2, max_features=75000),
                                   LinearSVC(random_state=42)),
    }


def train(data_dir=DATA, output=ROOT):
    output.mkdir(parents=True, exist_ok=True)
    splits, counts = load_splits(data_dir)
    x_train, y_train = xy(splits["train"])
    scores = {"counts": counts, "models": {}}
    fitted = {}
    for name, model in models().items():
        model.fit(x_train, y_train)
        fitted[name] = model
        scores["models"][name] = {}
        for split in ("dev", "test"):
            x, y = xy(splits[split])
            pred = model.predict(x)
            scores["models"][name][split] = {
                "accuracy": float(accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro")),
                "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
                "per_class": classification_report(y, pred, labels=LABELS, output_dict=True,
                                                    zero_division=0),
            }
    # Choose based on dev, not test. Test is reported once as a held-out check.
    best = max(("word", "character"),
               key=lambda n: scores["models"][n]["dev"]["macro_f1"])
    scores["selected_by_dev_macro_f1"] = best
    joblib.dump(fitted[best], output / "model.joblib")
    demo_text = [x[0] for x in DEMO]
    scores["demo"] = [
        {"text": text, "illustrative_label": gold, **{n: str(fitted[n].predict([normalize(text)])[0])
                       for n in ("word", "character")}} for text, gold in DEMO
    ]
    (output / "metrics.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    matrices = [scores["models"][name]["test"]["confusion"] for name in ("word", "character")]
    vmax = max(max(max(row) for row in cm) for cm in matrices)
    for ax, name, cm in zip(axes, ("word", "character"), matrices):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(title=name.title() + " n-grams", xlabel="Predicted", ylabel="Actual",
               xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS)
        for i, row in enumerate(cm):
            for j, n in enumerate(row):
                ax.text(j, i, str(n), ha="center", va="center",
                        color="white" if n > vmax*0.55 else "#18324a")
    fig.colorbar(im, ax=axes, shrink=.8)
    fig.savefig(output / "confusion.png", dpi=160)
    plt.close(fig)
    print("Split counts:", counts)
    print("Model        Dev F1     Test F1   Test accuracy")
    for name, m in scores["models"].items():
        print(f"{name:12} {m['dev']['macro_f1']:8.3f} {m['test']['macro_f1']:10.3f} {m['test']['accuracy']:12.3f}")
    print("Selected:", best)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=ROOT)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Retrieve the pinned SentiMix dataset files")
    sub.add_parser("train", help="Train, evaluate and save the development-selected model")
    pred = sub.add_parser("predict", help="Classify a new text using the locally trained model")
    pred.add_argument("text")
    args = p.parse_args()
    if args.command == "download":
        download(args.data_dir)
    elif args.command == "train":
        train(args.data_dir, args.output)
    else:
        model = joblib.load(args.output / "model.joblib")
        print(model.predict([normalize(args.text)])[0])


if __name__ == "__main__":
    main()

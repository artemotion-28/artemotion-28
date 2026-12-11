"""
Shared helpers for the dataset-paper baselines (development data only).

Paths, data loading, cached image/text embeddings, and scoring through the
official scorers (../scorers) so every number matches the benchmark's scoring.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

BENCHMARK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.dirname(BENCHMARK)
SCORERS = os.path.join(BENCHMARK, "scorers")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

POSITIVE = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE = {"anger", "disgust", "fear", "sadness"}
EMOTIONS = sorted(POSITIVE | NEGATIVE)
MIN_ANNOTATORS = 5
LANGUAGE_FIXES = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}

DEV_INPUT = {st: os.path.join(REPO, "phase_inputs", "dev", "{}_test.csv".format(st))
             for st in ("st1", "st2", "st3")}
DEV_REFERENCE = {st: os.path.join(BENCHMARK, "dev_reference", st)
                 for st in ("st1", "st2", "st3")}


def annotations():
    """The public train+val annotations, with language names normalised."""
    df = pd.read_csv(os.path.join(REPO, "annotations", "artelingo28_train_val.csv"))
    df["language"] = df["language"].str.strip().replace(LANGUAGE_FIXES)
    df["image_name"] = df["image_name"].str.strip()
    df["emotion"] = df["emotion"].str.strip().str.lower()
    return df


def shares(df, split):
    """Positive count k and annotator count n per eligible (painting, language)."""
    rows = df[(df["split"] == split) & df["emotion"].isin(POSITIVE | NEGATIVE)].copy()
    rows["positive"] = rows["emotion"].isin(POSITIVE).astype(int)
    out = rows.groupby(["painting", "language"])["positive"].agg(k="sum", n="size").reset_index()
    out = out[out["n"] >= MIN_ANNOTATORS].reset_index(drop=True)
    return out.assign(p=out["k"] / out["n"])


def language_prior(train_shares):
    totals = train_shares.groupby("language")[["k", "n"]].sum()
    overall = train_shares["k"].sum() / train_shares["n"].sum()
    return (totals["k"] / totals["n"]).to_dict(), overall


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def image_embeddings(encoder, names):
    """L2-normalised image embeddings for the public images, cached per encoder."""
    import torch
    from PIL import Image

    path = os.path.join(CACHE, "img_{}.npz".format(encoder.replace("/", "_")))
    if os.path.exists(path):
        cached = np.load(path, allow_pickle=True)
        if set(names) <= set(cached["names"]):
            return dict(zip(cached["names"], cached["features"]))
    names = sorted(names)
    dev = device()
    if "clip" in encoder:
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(encoder).to(dev).eval()
        processor = CLIPProcessor.from_pretrained(encoder)
        embed = lambda batch: model.get_image_features(**batch)
    elif "siglip" in encoder:
        # The image processor alone: the full processor also loads a text
        # tokenizer, which needs sentencepiece.
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(encoder).to(dev).eval()
        processor = AutoImageProcessor.from_pretrained(encoder)
        embed = lambda batch: model.get_image_features(**batch)
    else:  # DINOv2 and other plain vision backbones: CLS token
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(encoder).to(dev).eval()
        processor = AutoImageProcessor.from_pretrained(encoder)
        embed = lambda batch: model(**batch).last_hidden_state[:, 0]
    batches = []
    for start in range(0, len(names), 32):
        images = [Image.open(os.path.join(REPO, "images", n)).convert("RGB")
                  for n in names[start:start + 32]]
        with torch.no_grad():
            batch = processor(images=images, return_tensors="pt").to(dev)
            batches.append(torch.nn.functional.normalize(embed(batch), dim=-1).float().cpu().numpy())
    features = np.concatenate(batches)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, names=np.array(names), features=features)
    return dict(zip(names, features))


def text_embeddings(encoder, texts, prefix=""):
    """L2-normalised sentence embeddings for unique texts, cached per encoder."""
    from sentence_transformers import SentenceTransformer

    path = os.path.join(CACHE, "txt_{}.npz".format(encoder.replace("/", "_")))
    texts = sorted(set(texts))
    if os.path.exists(path):
        cached = np.load(path, allow_pickle=True)
        if set(texts) <= set(cached["texts"]):
            return dict(zip(cached["texts"], cached["features"]))
    model = SentenceTransformer(encoder, device=device())
    features = model.encode([prefix + t for t in texts], batch_size=128, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, texts=np.array(texts, dtype=object), features=features)
    return dict(zip(texts, features))


def slug(name):
    """File-system-safe name of a system."""
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def score(subtask, files, name):
    """Score prediction files {filename: DataFrame} with the official dev scorer."""
    with tempfile.TemporaryDirectory() as tmp:
        res, ref, out = (os.path.join(tmp, d) for d in ("in/res", "in/ref", "out"))
        for d in (res, ref, out):
            os.makedirs(d)
        for filename, frame in files.items():
            frame.to_csv(os.path.join(res, filename), index=False)
        for filename in os.listdir(DEV_REFERENCE[subtask]):
            with open(os.path.join(DEV_REFERENCE[subtask], filename), "rb") as src, \
                    open(os.path.join(ref, filename), "wb") as dst:
                dst.write(src.read())
        scorer = os.path.join(SCORERS, subtask, "scoring.py")
        run = subprocess.run([sys.executable, scorer, os.path.join(tmp, "in"), out],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
        scores = json.load(open(os.path.join(out, "scores.json")))
    keep = os.path.join(RESULTS, "predictions", subtask, slug(name))
    os.makedirs(keep, exist_ok=True)
    for filename, frame in files.items():
        frame.to_csv(os.path.join(keep, filename), index=False)
    with open(os.path.join(keep, "system.txt"), "w", encoding="utf-8") as handle:
        handle.write(name + "\n")
    with open(os.path.join(RESULTS, "{}_dev.jsonl".format(subtask)), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"system": name, **scores}) + "\n")
    print("{:<48s} {}".format(name, scores))
    return scores

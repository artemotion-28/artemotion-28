"""Shared paths, data loading and scoring for the ArtEmotion-28 GPU jobs.

Everything here uses the public train/val release and the development
inputs only.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

BENCHMARK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.dirname(BENCHMARK)
IMAGES = os.path.join(REPO, "images")
DEV_INPUT = {st: os.path.join(REPO, "phase_inputs", "dev", "{}_test.csv".format(st)) for st in ("st1", "st2", "st3")}
DEV_REFERENCE = {st: os.path.join(BENCHMARK, "dev_reference", st) for st in ("st1", "st2", "st3")}
SCORER = {st: os.path.join(BENCHMARK, "scorers", st, "scoring.py") for st in ("st1", "st2", "st3")}
RESULTS = os.path.join(BENCHMARK, "vlm", "outputs")
RAW = RESULTS

# Same order as the official ST1 scorer. The first four are positive.
EMOTIONS = ("amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness")
POSITIVE = EMOTIONS[:4]
MIN_ANNOTATORS = 5
LANGUAGE_FIXES = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}


def slug(model_name):
    return model_name.split("/")[-1].replace(".", "-")


def annotations():
    """Public train+val annotations restricted to the eight emotions."""
    df = pd.read_csv(os.path.join(REPO, "annotations", "artelingo28_train_val.csv"))
    df["language"] = df["language"].str.strip().replace(LANGUAGE_FIXES)
    df["image_name"] = df["image_name"].str.strip()
    df["emotion"] = df["emotion"].str.strip().str.lower()
    return df[df["emotion"].isin(EMOTIONS)].reset_index(drop=True)


def painting_language_pairs(df):
    """Every (painting, language) with at least five annotators, train and val."""
    counts = df.groupby(["painting", "language", "split"]).size().reset_index(name="n")
    counts = counts[counts["n"] >= MIN_ANNOTATORS]
    image_of = df.groupby("painting")["image_name"].first()
    return counts.assign(image=counts["painting"].map(image_of))[["painting", "language", "split", "image"]]


def score(subtask, files, name):
    """Score {filename: DataFrame} with the official dev scorer; log to results/scores.jsonl."""
    tmp = tempfile.mkdtemp()
    try:
        res, ref, out = (os.path.join(tmp, d) for d in ("in/res", "in/ref", "out"))
        for d in (res, ref, out):
            os.makedirs(d)
        for filename, frame in files.items():
            frame.to_csv(os.path.join(res, filename), index=False)
        for filename in os.listdir(DEV_REFERENCE[subtask]):
            shutil.copy(os.path.join(DEV_REFERENCE[subtask], filename), ref)
        run = subprocess.run([sys.executable, SCORER[subtask], os.path.join(tmp, "in"), out],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr or run.stdout)
        with open(os.path.join(out, "scores.json")) as handle:
            scores = json.load(handle)
    finally:
        shutil.rmtree(tmp)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "scores.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"subtask": subtask, "system": name, **scores}) + "\n")
    print("{:<60s} {}".format(name, scores))
    return scores

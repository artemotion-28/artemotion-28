"""
GPU results (zero-shot VLMs, fine-tuned mSigLIP) on the development data.

1. ST1: rebuild the official prediction files from the raw distributions (argmax),
   score them with the official scorer and save them for the bootstrap.
   Aya Vision is excluded: its letter mass is ~0, so the prompt did not work for it.
2. ST3: does persona prompting add anything to the language prior? Logistic
   regression on training (painting, language) shares with the language one-hot
   plus persona features:
     shared        logit(p_lang)
     by language   logit(p_lang) x language
     contrast      logit(p_lang) - logit(p_none), and logit(p_none)
   where p_lang is the persona's positive probability for "a typical <language>
   speaker" and p_none for "a typical person". Only the first term of
   "contrast" varies across a painting's languages, so it alone can add contrast.
3. ST2: the multi-source model (with and without CLIP) plus the target's persona
   features.

Raw outputs: ../vlm/outputs/ (written by ../vlm/vlm_probe.py and finetune_msiglip.py)
"""
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import common
import st2_models

RAW = os.path.join(common.BENCHMARK, "vlm", "outputs")
VLMS = {"Qwen2-5-VL-7B-Instruct": "Qwen2.5-VL-7B", "gemma-3-12b-it": "Gemma 3 12B"}
P_COLS = ["p_" + e for e in common.EMOTIONS]
POS_COLS = ["p_" + e for e in sorted(common.POSITIVE)]


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def argmax_labels(frame):
    return [common.EMOTIONS[i] for i in frame[["p_" + e for e in common.EMOTIONS]].to_numpy().argmax(1)]


def st1():
    dev = pd.read_csv(common.DEV_INPUT["st1"])
    for slug, label in list(VLMS.items()) + [("aya-expanse-8b", "Aya Expanse 8B")]:
        text = pd.read_csv(os.path.join(RAW, "st1_text__{}.csv.gz".format(slug)))
        text = text.assign(label=argmax_labels(text))
        text_run = dev.merge(text[["language", "caption", "label"]], on=["language", "caption"], how="left")[["id", "label"]]
        assert text_run["label"].notna().all()
        image_path = os.path.join(RAW, "st1_image__{}.csv.gz".format(slug))
        if os.path.exists(image_path):
            image = pd.read_csv(image_path)
            multi = dev[["id"]].merge(image.assign(label=argmax_labels(image))[["id", "label"]], on="id")
            common.score("st1", {"predictions_text.csv": text_run, "predictions_multimodal.csv": multi},
                         "ST1 zero-shot {}".format(label))
        else:
            common.score("st1", {"predictions_text.csv": text_run, "predictions_multimodal.csv": text_run},
                         "ST1 zero-shot {} (text only)".format(label))
    folder = os.path.join(RAW, "msiglip")
    common.score("st1", {f: pd.read_csv(os.path.join(folder, f)) for f in ("predictions_text.csv", "predictions_multimodal.csv")},
                 "ST1 fine-tuned mSigLIP")


def persona_table(slug):
    """(painting, language) -> (logit p_lang, logit p_none)."""
    raw = pd.read_csv(os.path.join(RAW, "persona__{}.csv.gz".format(slug)))
    raw = raw.assign(p=raw[POS_COLS].sum(axis=1))
    none = raw[raw["language"] == "none"].set_index("painting")["p"]
    lang = raw[raw["language"] != "none"].copy()
    lang["x_lang"] = logit(lang["p"].to_numpy())
    lang["x_none"] = logit(lang["painting"].map(none).to_numpy())
    return lang.set_index(["painting", "language"])[["x_lang", "x_none"]]


def st3_features(rows, persona, index, variant):
    onehot = np.zeros((len(rows), len(index)))
    for r, language in enumerate(rows["language"]):
        onehot[r, index[language]] = 1
    x = persona.loc[list(zip(rows["painting"], rows["language"]))]
    xl, xn = x["x_lang"].to_numpy()[:, None], x["x_none"].to_numpy()[:, None]
    if variant == "shared":
        return np.hstack([onehot, xl])
    if variant == "by language":
        return np.hstack([onehot, onehot * xl])
    return np.hstack([onehot, xl - xn, xn])


def st3():
    df = common.annotations()
    train = common.shares(df, "train")
    index = {l: i for i, l in enumerate(sorted(train["language"].unique()))}
    test = pd.read_csv(common.DEV_INPUT["st3"])
    keys = test[["painting", "language"]]
    for slug, label in VLMS.items():
        persona = persona_table(slug)
        for variant in ("shared", "by language", "contrast"):
            X = st3_features(train, persona, index, variant)
            model = LogisticRegression(C=1.0, max_iter=5000).fit(
                np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))],
                sample_weight=np.r_[train["k"], train["n"] - train["k"]])
            q = model.predict_proba(st3_features(test, persona, index, variant))[:, 1]
            common.score("st3", {"predictions.csv": keys.assign(p_positive=np.round(q, 6))},
                         "ST3 prior + persona {} ({})".format(label, variant))


class MultiSourcePersona(st2_models.MultiSource):
    def __init__(self, languages, prior, image, persona):
        super().__init__(languages, prior, image)
        self.persona = persona

    def row(self, painting, target, revealed):
        x_lang, x_none = self.persona.loc[(painting, target)]
        return np.concatenate([super().row(painting, target, revealed), [x_lang - x_none, x_none]])


def st2():
    df = common.annotations()
    train = common.shares(df, "train")
    prior, _ = common.language_prior(train)
    languages = sorted(train["language"].unique())
    test = pd.read_csv(common.DEV_INPUT["st2"])
    keys = test[["painting", "source_language", "target_language"]]
    image_of = df.groupby("painting")["image_name"].first()
    clip = common.image_embeddings("openai/clip-vit-base-patch32", set(image_of))
    paintings = sorted(set(train["painting"]) | set(test["painting"]))
    pca = PCA(st2_models.IMAGE_DIMS, random_state=0).fit(
        np.stack([clip[image_of[p]] for p in sorted(set(train["painting"]))]))
    reduced = dict(zip(paintings, pca.transform(np.stack([clip[image_of[p]] for p in paintings]))))

    original = st2_models.MultiSource
    for slug, label in VLMS.items():
        persona = persona_table(slug)
        st2_models.MultiSource = lambda langs, pr, img, _p=persona: MultiSourcePersona(langs, pr, img, _p)
        try:
            for image, name in ((None, "multi-source"), (reduced, "multi-source + CLIP image")):
                q = st2_models.multi_source(train, test, prior, languages, image, np.random.default_rng(0), C=1.0)
                common.score("st2", {"predictions.csv": keys.assign(p_positive=np.round(q, 6))},
                             "ST2 {} + persona {}".format(name, label))
        finally:
            st2_models.MultiSource = original


if __name__ == "__main__":
    st1()
    st3()
    st2()

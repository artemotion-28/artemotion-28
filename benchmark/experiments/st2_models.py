"""
ST2 baselines beyond the official source/prior blend (development data).

  pair calibration  a logistic map from source share to target share, fitted
                    separately for each (source, target) language pair
  multi-source      logistic regression on every revealed language of the
                    painting, with target-specific weights
  + image           multi-source plus CLIP features with target-specific weights

Training examples imitate the evaluation: each training painting's languages
are split at random into revealed and hidden, several times over.
"""
import collections

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import common

SPLITS_PER_PAINTING = 5
IMAGE_DIMS = 32
MIN_PAIR_TRIPLES = 20


def logit(p):
    p = np.clip(p, 0.05, 0.95)
    return np.log(p / (1 - p))


def weighted_fit(X, k, n, C):
    """Logistic regression on counts: k positive and n - k negative annotators per row."""
    return LogisticRegression(C=C, max_iter=5000).fit(
        np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[k, n - k])


def blend(train, prior, overall, test):
    pairs = train.merge(train, on="painting", suffixes=("_s", "_t"))
    pairs = pairs[pairs["language_s"] != pairs["language_t"]]
    target_prior = pairs["language_t"].map(prior)
    best = min(np.linspace(0, 1, 21), key=lambda w: np.mean(
        -(pairs["k_t"] * np.log2(np.clip(w * pairs["p_s"] + (1 - w) * target_prior, .01, .99))
          + (pairs["n_t"] - pairs["k_t"]) * np.log2(1 - np.clip(w * pairs["p_s"] + (1 - w) * target_prior, .01, .99)))
        / pairs["n_t"]))
    return best * test["source_p_positive"] + (1 - best) * test["target_language"].map(prior).fillna(overall)


def pair_calibration(train, test, fallback):
    pairs = train.merge(train, on="painting", suffixes=("_s", "_t"))
    pairs = pairs[pairs["language_s"] != pairs["language_t"]]
    models = {}
    for (s, t), rows in pairs.groupby(["language_s", "language_t"]):
        if len(rows) >= MIN_PAIR_TRIPLES:
            models[(s, t)] = weighted_fit(logit(rows["p_s"].to_numpy())[:, None], rows["k_t"], rows["n_t"], C=1.0)
    out = fallback.copy()
    for (s, t), index in test.groupby(["source_language", "target_language"]).groups.items():
        if (s, t) in models:
            x = logit(test.loc[index, "source_p_positive"].to_numpy())[:, None]
            out[index] = models[(s, t)].predict_proba(x)[:, 1]
    return out


class MultiSource:
    """Features for a (painting, hidden target) given the painting's revealed shares."""

    def __init__(self, languages, prior, image=None):
        self.languages = languages
        self.index = {l: i for i, l in enumerate(languages)}
        self.prior = prior
        self.image = image  # painting -> reduced image vector, or None

    def row(self, painting, target, revealed):
        L = len(self.languages)
        onehot = np.zeros(L)
        onehot[self.index[target]] = 1
        present, centred = np.zeros(L), np.zeros(L)
        for language, share in revealed.items():
            if language in self.index:
                present[self.index[language]] = 1
                centred[self.index[language]] = share - self.prior.get(language, 0.5)
        mean = np.mean([s - self.prior.get(l, 0.5) for l, s in revealed.items()]) if revealed else 0.0
        parts = [onehot, present, centred, onehot * mean]
        if self.image is not None:
            img = self.image[painting]
            parts += [img, (onehot[:, None] * img[None, :]).ravel()]
        return np.concatenate(parts)


def training_examples(train, rng):
    by_painting = {p: rows for p, rows in train.groupby("painting")}
    examples = []
    for painting, rows in by_painting.items():
        if len(rows) < 2:
            continue
        languages = rows["language"].tolist()
        share = dict(zip(rows["language"], rows["p"]))
        counts = dict(zip(rows["language"], zip(rows["k"], rows["n"])))
        for _ in range(SPLITS_PER_PAINTING):
            order = rng.permutation(languages)
            n_hidden = len(order) - len(order) // 2
            hidden, revealed = order[len(order) - n_hidden:], order[:len(order) - n_hidden]
            if len(revealed) == 0:
                continue
            for target in hidden:
                examples.append((painting, target, {l: share[l] for l in revealed}, *counts[target]))
    return examples


def multi_source(train, test, prior, languages, image, rng, C):
    featurise = MultiSource(languages, prior, image)
    examples = training_examples(train, rng)
    X = np.stack([featurise.row(p, t, r) for p, t, r, _, _ in examples])
    k = np.array([e[3] for e in examples])
    n = np.array([e[4] for e in examples])
    model = weighted_fit(X, k, n, C)
    revealed = {p: dict(zip(rows["source_language"], rows["source_p_positive"]))
                for p, rows in test.groupby("painting")}
    Xt = np.stack([featurise.row(p, t, revealed[p]) for p, t in zip(test["painting"], test["target_language"])])
    return model.predict_proba(Xt)[:, 1]


def main():
    rng = np.random.default_rng(0)
    df = common.annotations()
    train = common.shares(df, "train")
    prior, overall = common.language_prior(train)
    languages = sorted(train["language"].unique())
    test = pd.read_csv(common.DEV_INPUT["st2"])
    keys = test[["painting", "source_language", "target_language"]]
    submit = lambda q, name: common.score("st2", {"predictions.csv": keys.assign(p_positive=np.round(q, 6))}, name)

    base = blend(train, prior, overall, test)
    submit(base, "ST2 source/prior blend (official baseline)")
    submit(pair_calibration(train, test, base), "ST2 per-pair calibration")
    submit(multi_source(train, test, prior, languages, None, rng, C=1.0), "ST2 multi-source")

    image_of = df.groupby("painting")["image_name"].first()
    clip = common.image_embeddings("openai/clip-vit-base-patch32", set(image_of))
    paintings = sorted(set(train["painting"]) | set(test["painting"]))
    pca = PCA(IMAGE_DIMS, random_state=0).fit(np.stack([clip[image_of[p]] for p in sorted(set(train["painting"]))]))
    reduced = dict(zip(paintings, pca.transform(np.stack([clip[image_of[p]] for p in paintings]))))
    submit(multi_source(train, test, prior, languages, reduced, rng, C=1.0), "ST2 multi-source + CLIP image")


if __name__ == "__main__":
    main()

"""
ST3 baselines beyond the official CLIP model (development data).

  image encoders   CLIP ViT-B/32, SigLIP and DINOv2 features, each with the
                   official head (logistic regression on image, language and
                   their interaction) and with shared image weights only
  metadata         WikiArt style and genre with language-specific weights, no pixels
  nearest paintings
                   each language's mean share over the k most similar training
                   paintings (CLIP), shrunk towards the language prior
"""
import numpy as np
import pandas as pd

import common

C = 0.3
NEIGHBOURS = 25
SHRINK = 5.0  # pseudo-annotators of language prior in the neighbour average


def head_features(vectors, languages, index, language_specific):
    onehot = np.zeros((len(vectors), len(index)))
    for row, language in enumerate(languages):
        if language in index:
            onehot[row, index[language]] = 1
    parts = [vectors, onehot]
    if language_specific:
        parts.append((onehot[:, :, None] * vectors[:, None, :]).reshape(len(vectors), -1))
    return np.hstack(parts)


def fit_predict(train, test, vector_of, index, language_specific):
    from sklearn.linear_model import LogisticRegression
    X = head_features(np.stack([vector_of[p] for p in train["painting"]]), train["language"], index, language_specific)
    model = LogisticRegression(C=C, max_iter=3000).fit(
        np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))],
        sample_weight=np.r_[train["k"], train["n"] - train["k"]])
    Xt = head_features(np.stack([vector_of[p] for p in test["painting"]]), test["language"], index, language_specific)
    return model.predict_proba(Xt)[:, 1]


def metadata_vectors(df):
    meta = df.groupby("painting")[["art_style", "genre"]].first()
    dummies = pd.get_dummies(meta, columns=["art_style", "genre"]).astype(float)
    return {p: v for p, v in zip(dummies.index, dummies.to_numpy())}


def nearest_paintings(train, test, embedding, prior, overall):
    train_paintings = sorted(set(train["painting"]))
    matrix = np.stack([embedding[p] for p in train_paintings])
    by_language = {l: dict(zip(rows["painting"], zip(rows["k"], rows["n"]))) for l, rows in train.groupby("language")}
    out = []
    for painting, language in zip(test["painting"], test["language"]):
        order = np.argsort(-(matrix @ embedding[painting]))
        counts = by_language.get(language, {})
        k = n = 0
        used = 0
        for i in order:
            if train_paintings[i] in counts:
                kk, nn = counts[train_paintings[i]]
                k, n, used = k + kk, n + nn, used + 1
                if used == NEIGHBOURS:
                    break
        base = prior.get(language, overall)
        out.append((k + SHRINK * base) / (n + SHRINK))
    return np.array(out)


def main():
    df = common.annotations()
    train = common.shares(df, "train")
    prior, overall = common.language_prior(train)
    index = {l: i for i, l in enumerate(sorted(train["language"].unique()))}
    test = pd.read_csv(common.DEV_INPUT["st3"])
    keys = test[["painting", "language"]]
    submit = lambda q, name: common.score("st3", {"predictions.csv": keys.assign(p_positive=np.round(q, 6))}, name)

    submit(test["language"].map(prior).fillna(overall).to_numpy(), "ST3 language prior")
    image_of = df.groupby("painting")["image_name"].first()
    for encoder, label in [("openai/clip-vit-base-patch32", "CLIP ViT-B/32"),
                           ("google/siglip-base-patch16-224", "SigLIP B/16"),
                           ("facebook/dinov2-base", "DINOv2-B")]:
        embedding = common.image_embeddings(encoder, set(image_of))
        vector_of = {p: embedding[image_of[p]] for p in image_of.index}
        submit(fit_predict(train, test, vector_of, index, False), "ST3 {}, shared weights".format(label))
        submit(fit_predict(train, test, vector_of, index, True), "ST3 {}, language-specific".format(label))
        if encoder.startswith("openai"):
            clip_of = vector_of

    submit(fit_predict(train, test, metadata_vectors(df), index, True), "ST3 style + genre metadata, language-specific")
    submit(nearest_paintings(train, test, clip_of, prior, overall), "ST3 nearest training paintings (CLIP)")


if __name__ == "__main__":
    main()

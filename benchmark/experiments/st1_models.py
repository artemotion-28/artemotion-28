"""
ST1 baselines with frozen encoders (development data).

Text-only run: logistic regression on a multilingual sentence embedding of the
caption plus the language. Multimodal run: the same plus frozen image features.
Nothing is fine-tuned, so these run on a laptop; the official scorer reports the
image and text checks for each pair of runs.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common

C = 1.0
TEXT_ENCODERS = [
    ("sentence-transformers/LaBSE", "LaBSE", ""),
    ("intfloat/multilingual-e5-base", "mE5-base", "query: "),
]
IMAGE_ENCODERS = [
    ("openai/clip-vit-base-patch32", "CLIP"),
    ("google/siglip-base-patch16-224", "SigLIP"),
]


def language_onehot(languages, index):
    out = np.zeros((len(languages), len(index)))
    for row, language in enumerate(languages):
        out[row, index[language]] = 1
    return out


def fit_predict(X, y, Xt):
    model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)
    return model.predict(Xt)


def tfidf_baseline(train, test, names):
    """The starter-kit baseline: character n-gram TF-IDF + linear SVM, CLIP added for the multimodal run."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=100_000)
    X = vectorizer.fit_transform(train["caption"].astype(str))
    Xt = vectorizer.transform(test["caption"].astype(str))
    text_run = LinearSVC(class_weight="balanced").fit(X, train["emotion"]).predict(Xt)
    clip = common.image_embeddings("openai/clip-vit-base-patch32", names)
    I = csr_matrix(np.stack([2 * clip[n] for n in train["image_name"]]))
    It = csr_matrix(np.stack([2 * clip[n] for n in test["image"].str.strip()]))
    multi_run = LinearSVC(class_weight="balanced").fit(hstack([X, I]).tocsr(), train["emotion"]).predict(hstack([Xt, It]).tocsr())
    common.score("st1", {
        "predictions_text.csv": pd.DataFrame({"id": test["id"], "label": text_run}),
        "predictions_multimodal.csv": pd.DataFrame({"id": test["id"], "label": multi_run}),
    }, "ST1 TF-IDF char 2-4 + linear SVM (+ CLIP)")


def main():
    df = common.annotations()
    train = df[(df["split"] == "train") & df["emotion"].isin(common.EMOTIONS)].reset_index(drop=True)
    test = pd.read_csv(common.DEV_INPUT["st1"])
    index = {l: i for i, l in enumerate(sorted(train["language"].unique()))}
    lang_train, lang_test = language_onehot(train["language"], index), language_onehot(test["language"], index)
    names = set(train["image_name"]) | set(test["image"].str.strip())

    tfidf_baseline(train, test, names)

    for encoder, label, prefix in TEXT_ENCODERS:
        texts = common.text_embeddings(encoder, list(train["caption"].astype(str)) + list(test["caption"].astype(str)), prefix)
        T = np.stack([texts[c] for c in train["caption"].astype(str)])
        Tt = np.stack([texts[c] for c in test["caption"].astype(str)])
        text_run = fit_predict(np.hstack([T, lang_train]), train["emotion"], np.hstack([Tt, lang_test]))
        for image_encoder, image_label in IMAGE_ENCODERS:
            images = common.image_embeddings(image_encoder, names)
            I = np.stack([images[n] for n in train["image_name"]])
            It = np.stack([images[n] for n in test["image"].str.strip()])
            multi_run = fit_predict(np.hstack([T, I, lang_train]), train["emotion"], np.hstack([Tt, It, lang_test]))
            common.score("st1", {
                "predictions_text.csv": pd.DataFrame({"id": test["id"], "label": text_run}),
                "predictions_multimodal.csv": pd.DataFrame({"id": test["id"], "label": multi_run}),
            }, "ST1 frozen {} + {}, logistic regression".format(label, image_label))


if __name__ == "__main__":
    main()

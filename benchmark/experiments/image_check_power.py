"""
Size and power of the ST1 image check (one-sided McNemar on real/decoy pairs).

Size: runs that ignore the image. Start from the text part of a real model
(image weight alpha = 0) and replace each row's label, independently, with a
random label at rate r. Any randomness that does not depend on the image is
equally likely to help the real row or its decoy, so the check should pass at
about alpha = 5%. We compare with the naive rule "macro-F1 on real rows above
macro-F1 on decoys".

Power: frozen mE5-base + CLIP logistic regression, with its image logits
multiplied by alpha in [0, 1]: alpha = 0 ignores the image, alpha = 1 is the
fitted model. For each alpha we report the dev macro-F1, the gain over
alpha = 0, and how often the check passes on resampled evaluation sets of the
test set's size (pairs resampled by painting).

Writes results/image_check_power.md and .json.
"""
import json
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common

ALPHAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
NOISE = [0.05, 0.1, 0.2, 0.4]
REPLICATES = 1000
TEST_PAIRS = 5854
LEVEL = 0.05
SEED = 0
INDEX = {e: i for i, e in enumerate(common.EMOTIONS)}


def mcnemar_p(real_only, decoy_only):
    """Same as the official scorer: exact tail for n <= 50, else continuity-corrected normal."""
    n = real_only + decoy_only
    if n == 0:
        return 1.0
    if n <= 50:
        return sum(math.comb(n, k) for k in range(real_only, n + 1)) / 2.0 ** n
    z = (real_only - decoy_only - 1) / math.sqrt(n)
    return 0.5 * math.erfc(z / math.sqrt(2))


class Pairs:
    """Real rows and their decoys, aligned pair by pair."""

    def __init__(self):
        ref = pd.read_csv(os.path.join(common.DEV_REFERENCE["st1"], "reference.csv"))
        inputs = pd.read_csv(common.DEV_INPUT["st1"])
        ref = ref.merge(inputs[["id", "image", "caption"]], on="id")
        real = ref[ref["role"] == "real"].set_index("pair")
        decoy = ref[ref["role"] == "decoy"].set_index("pair").loc[real.index]
        self.real, self.decoy = real.reset_index(), decoy.reset_index()
        self.gold = self.real["label"].map(INDEX).to_numpy()
        assert (self.decoy["label"].map(INDEX).to_numpy() == self.gold).all()
        assert (self.decoy["caption"].to_numpy() == self.real["caption"].to_numpy()).all()
        languages, self.lang = np.unique(self.real["language"], return_inverse=True)
        self.L = len(languages)
        self.paintings, self.cluster = np.unique(self.real["image"].str.strip(), return_inverse=True)
        self.rows_of = [np.where(self.cluster == c)[0] for c in range(len(self.paintings))]

    def macro_f1(self, pred, weights):
        cells = self.lang * 64 + self.gold * 8 + pred
        confusion = np.bincount(cells, weights=weights, minlength=self.L * 64).reshape(self.L, 8, 8)
        tp = np.einsum("lcc->lc", confusion)
        denom = confusion.sum(2) + confusion.sum(1)
        f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
        present = confusion.sum(2) > 0
        return ((f1 * present).sum(1) / np.maximum(present.sum(1), 1)).mean()

    def check(self, pred_real, pred_decoy, weights):
        right_real, right_decoy = pred_real == self.gold, pred_decoy == self.gold
        real_only = int(np.sum(weights * (right_real & ~right_decoy)))
        decoy_only = int(np.sum(weights * (~right_real & right_decoy)))
        naive = self.macro_f1(pred_real, weights) > self.macro_f1(pred_decoy, weights)
        return mcnemar_p(real_only, decoy_only) < LEVEL, naive

    def resample(self, rng, size):
        """Pair weights for a resampled set of about `size` pairs, drawn by painting."""
        weights = np.zeros(len(self.gold))
        total = 0
        while total < size:
            rows = self.rows_of[rng.integers(len(self.rows_of))]
            weights[rows] += 1
            total += len(rows)
        return weights


def fit_model(pairs):
    """Frozen mE5-base + CLIP logistic regression; returns text and image logits for real and decoy rows."""
    df = common.annotations()
    train = df[(df["split"] == "train") & df["emotion"].isin(common.EMOTIONS)].reset_index(drop=True)
    captions = list(train["caption"].astype(str)) + list(pairs.real["caption"].astype(str))
    texts = common.text_embeddings("intfloat/multilingual-e5-base", captions, "query: ")
    names = set(train["image_name"]) | set(pairs.real["image"].str.strip()) | set(pairs.decoy["image"].str.strip())
    images = common.image_embeddings("openai/clip-vit-base-patch32", names)
    index = {l: i for i, l in enumerate(sorted(train["language"].unique()))}

    def onehot(languages):
        out = np.zeros((len(languages), len(index)))
        out[np.arange(len(languages)), [index[l] for l in languages]] = 1
        return out

    T = np.stack([texts[c] for c in train["caption"].astype(str)])
    I = np.stack([images[n] for n in train["image_name"]])
    model = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(
        np.hstack([T, I, onehot(train["language"])]), train["emotion"].map(INDEX))
    d_text, d_image = T.shape[1], I.shape[1]
    W = model.coef_
    W_text = np.vstack([W[:, :d_text].T, W[:, d_text + d_image:].T])
    W_image = W[:, d_text:d_text + d_image].T

    Tt = np.stack([texts[c] for c in pairs.real["caption"].astype(str)])
    text_logits = np.hstack([Tt, onehot(pairs.real["language"])]) @ W_text + model.intercept_
    image_real = np.stack([images[n] for n in pairs.real["image"].str.strip()]) @ W_image
    image_decoy = np.stack([images[n] for n in pairs.decoy["image"].str.strip()]) @ W_image
    return text_logits, image_real, image_decoy


def main():
    rng = np.random.default_rng(SEED)
    pairs = Pairs()
    text_logits, image_real, image_decoy = fit_model(pairs)
    full = np.ones(len(pairs.gold))
    out = {"power": [], "size": []}

    base = (text_logits).argmax(1)
    base_f1 = pairs.macro_f1(base, full)
    for alpha in ALPHAS:
        pred_real = (text_logits + alpha * image_real).argmax(1)
        pred_decoy = (text_logits + alpha * image_decoy).argmax(1)
        f1 = pairs.macro_f1(pred_real, full)
        passes = naive = 0
        for _ in range(REPLICATES):
            w = pairs.resample(rng, TEST_PAIRS)
            p, n = pairs.check(pred_real, pred_decoy, w)
            passes += p
            naive += n
        dev_pass, _ = pairs.check(pred_real, pred_decoy, full)
        changed = float(np.mean(pred_real != base))
        out["power"].append({"alpha": alpha, "f1": round(f1, 4), "gain": round(f1 - base_f1, 4),
                             "rows_changed_by_image": round(changed, 4), "dev_pass": bool(dev_pass),
                             "power_test_size": passes / REPLICATES, "naive_pass_test_size": naive / REPLICATES})
        print(out["power"][-1], flush=True)

    label_prior = np.bincount(pairs.gold, minlength=8) / len(pairs.gold)
    for r in NOISE:
        passes = naive = 0
        for _ in range(REPLICATES):
            noisy = []
            for _side in (0, 1):
                flip = rng.random(len(base)) < r
                noisy.append(np.where(flip, rng.choice(8, size=len(base), p=label_prior), base))
            p, n = pairs.check(noisy[0], noisy[1], full)
            passes += p
            naive += n
        out["size"].append({"noise_rate": r, "mcnemar_pass": passes / REPLICATES, "naive_pass": naive / REPLICATES})
        print(out["size"][-1], flush=True)

    with open(os.path.join(common.RESULTS, "image_check_power.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    lines = ["# ST1 image check: size and power (dev; {} replicates; test size {} pairs)".format(REPLICATES, TEST_PAIRS), "",
             "## Size: image-ignoring runs with random label noise (full dev set)", "",
             "| Noise rate | McNemar pass rate | Naive rule pass rate |", "|---|---|---|"]
    lines += ["| {} | {:.3f} | {:.3f} |".format(s["noise_rate"], s["mcnemar_pass"], s["naive_pass"]) for s in out["size"]]
    lines += ["", "## Power: mE5 + CLIP with image logits scaled by alpha", "",
              "| alpha | dev macro-F1 | gain over alpha=0 | rows changed | passes on dev | power at test size | naive rule at test size |",
              "|---|---|---|---|---|---|---|"]
    lines += ["| {} | {:.3f} | {:+.3f} | {:.1%} | {} | {:.3f} | {:.3f} |".format(
        p["alpha"], p["f1"], p["gain"], p["rows_changed_by_image"], "yes" if p["dev_pass"] else "no",
        p["power_test_size"], p["naive_pass_test_size"]) for p in out["power"]]
    with open(os.path.join(common.RESULTS, "image_check_power.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

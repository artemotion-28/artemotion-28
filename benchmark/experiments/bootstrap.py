"""
Paired bootstrap over development paintings for the comparisons in the paper.

Each resample draws the dev paintings with replacement; a painting drawn m
times gets weight m in every step of the official scorer's aggregation. All
systems of a subtask see the same draws, so differences are paired. Before
resampling, every metric is recomputed with all weights 1 and checked against
the official scorer's logged value.

Reads the prediction files saved by common.score (results/predictions/) and
writes results/bootstrap.md and results/bootstrap.json.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import common

B = 5000
SEED = 0
EPS = 0.01
ST2_MIN_PAIRS, ST2_MIN_PAINTINGS = 5, 3
ST3_MIN_LANGUAGES, ST3_MIN_PAIRS = 3, 20
ST1_MIN_CAPTIONS = 50


def saved(subtask):
    out = {}
    for folder in glob.glob(os.path.join(common.RESULTS, "predictions", subtask, "*")):
        with open(os.path.join(folder, "system.txt")) as handle:
            out[handle.read().strip()] = folder
    return out


def logged(subtask):
    rows = {}
    with open(os.path.join(common.RESULTS, "{}_dev.jsonl".format(subtask))) as handle:
        for line in handle:
            record = json.loads(line)
            rows[record["system"]] = record
    return rows


def log_loss(q, k, n):
    q = np.clip(q, EPS, 1 - EPS)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / n


# --------------------------------------------------------------------- ST1
class ST1:
    def __init__(self):
        ref = pd.read_csv(os.path.join(common.DEV_REFERENCE["st1"], "reference.csv"))
        inputs = pd.read_csv(common.DEV_INPUT["st1"])[["id", "image"]]
        ref = ref[ref["role"] == "real"].merge(inputs, on="id")
        self.ids = ref["id"].to_numpy()
        self.paintings, self.cluster = np.unique(ref["image"].str.strip(), return_inverse=True)
        languages, self.lang = np.unique(ref["language"], return_inverse=True)
        self.L = len(languages)
        self.gold = ref["label"].map({e: i for i, e in enumerate(common.EMOTIONS)}).to_numpy()
        counts = np.bincount(self.lang, minlength=self.L)
        self.ranked = counts >= ST1_MIN_CAPTIONS

    def labels(self, folder, run):
        frame = pd.read_csv(os.path.join(folder, "predictions_{}.csv".format(run))).set_index("id")
        return frame.loc[self.ids, "label"].map({e: i for i, e in enumerate(common.EMOTIONS)}).to_numpy()

    def metric(self, pred, w_rows):
        cells = self.lang * 64 + self.gold * 8 + pred
        confusion = np.bincount(cells, weights=w_rows, minlength=self.L * 64).reshape(self.L, 8, 8)
        tp = np.einsum("lcc->lc", confusion)
        support = confusion.sum(2)
        predicted = confusion.sum(1)
        denom = support + predicted
        f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
        present = support > 0
        per_language = (f1 * present).sum(1) / np.maximum(present.sum(1), 1)
        return per_language[self.ranked].mean()


# --------------------------------------------------------------------- ST2
class ST2:
    def __init__(self):
        ref = pd.read_csv(os.path.join(common.DEV_REFERENCE["st2"], "reference.csv"))
        triples = pd.read_csv(os.path.join(common.DEV_REFERENCE["st2"], "triples.csv"))
        gold = ref.set_index(["painting", "language"])
        keep = [((p, s) in gold.index) and ((p, t) in gold.index) for p, s, t in triples.itertuples(index=False)]
        self.triples = triples[keep].reset_index(drop=True)
        target = gold.loc[list(zip(self.triples["painting"], self.triples["target_language"]))]
        self.k, self.n = target["n_positive"].to_numpy(), target["n_annotators"].to_numpy()
        self.source = gold.loc[list(zip(self.triples["painting"], self.triples["source_language"])), "p_positive"].to_numpy()
        self.paintings, self.cluster = np.unique(self.triples["painting"], return_inverse=True)
        pairs = self.triples["source_language"] + "|" + self.triples["target_language"]
        pair_names, self.pair = np.unique(pairs, return_inverse=True)
        targets, self.target_of_pair = np.unique([p.split("|")[1] for p in pair_names], return_inverse=True)
        self.T = len(targets)
        _, self.target = np.unique(self.triples["target_language"], return_inverse=True)

    def predictions(self, frame):
        frame = frame.set_index(["painting", "source_language", "target_language"])["p_positive"]
        return frame.loc[list(self.triples.itertuples(index=False, name=None))].to_numpy()

    def metric(self, q, w_rows, w_paintings):
        loss = log_loss(q, self.k, self.n)
        weight = np.bincount(self.pair, weights=w_rows, minlength=self.pair.max() + 1)
        total = np.bincount(self.pair, weights=w_rows * loss, minlength=self.pair.max() + 1)
        alive = weight > 0
        pair_mean = np.where(alive, total / np.where(alive, weight, 1), 0.0)
        n_pairs = np.bincount(self.target_of_pair, weights=alive, minlength=self.T)
        sum_pairs = np.bincount(self.target_of_pair, weights=pair_mean, minlength=self.T)
        present = np.zeros((self.T, len(self.paintings)), bool)
        present[self.target[w_rows > 0], self.cluster[w_rows > 0]] = True
        eligible = (n_pairs >= ST2_MIN_PAIRS) & (present.sum(1) >= ST2_MIN_PAINTINGS)
        return (sum_pairs[eligible] / n_pairs[eligible]).mean()


# --------------------------------------------------------------------- ST3
class ST3:
    def __init__(self):
        ref = pd.read_csv(os.path.join(common.DEV_REFERENCE["st3"], "reference.csv"))
        self.ref = ref
        self.paintings, self.cluster = np.unique(ref["painting"], return_inverse=True)
        languages, self.lang = np.unique(ref["language"], return_inverse=True)
        self.ranked = np.bincount(self.lang) >= ST3_MIN_PAIRS
        self.L = len(languages)

    def predictions(self, frame):
        frame = frame.set_index(["painting", "language"])["p_positive"]
        return frame.loc[list(zip(self.ref["painting"], self.ref["language"]))].to_numpy()

    def per_painting_contrast(self, q):
        values = np.full(len(self.paintings), np.nan)
        for i, rows in pd.Series(np.arange(len(self.ref))).groupby(self.cluster):
            rows = rows.to_numpy()
            observed = self.ref["p_positive"].to_numpy()[rows]
            if len(rows) < ST3_MIN_LANGUAGES or observed.max() == observed.min():
                continue
            predicted = q[rows]
            if np.ptp(predicted) == 0:
                values[i] = 0.0
            else:
                values[i] = np.corrcoef(predicted, observed)[0, 1]
        return values

    def contrast(self, per_painting, w_paintings):
        ok = ~np.isnan(per_painting)
        return np.sum(per_painting[ok] * w_paintings[ok]) / np.sum(w_paintings[ok])

    def log_loss(self, q, w_rows):
        loss = log_loss(q, self.ref["n_positive"].to_numpy(), self.ref["n_annotators"].to_numpy())
        weight = np.bincount(self.lang, weights=w_rows, minlength=self.L)
        total = np.bincount(self.lang, weights=w_rows * loss, minlength=self.L)
        use = self.ranked & (weight > 0)
        return (total[use] / weight[use]).mean()


def summarise(full, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(full), "ci": [float(lo), float(hi)]}


def compare(name, a_full, b_full, a_draws, b_draws, better="higher"):
    diff = a_draws - b_draws
    lo, hi = np.percentile(diff, [2.5, 97.5])
    wrong = np.mean(diff <= 0) if better == "higher" else np.mean(diff >= 0)
    return {"comparison": name, "difference": float(a_full - b_full), "ci": [float(lo), float(hi)],
            "p_one_sided": float(wrong), "better": better}


def main():
    rng = np.random.default_rng(SEED)
    out = {"singles": {}, "comparisons": []}

    # ---- ST1: fusion gain per system, and gain differences
    st1 = ST1()
    logs = logged("st1")
    weights = rng.multinomial(len(st1.paintings), np.ones(len(st1.paintings)) / len(st1.paintings), size=B)
    st1_scores = {}
    for system, folder in sorted(saved("st1").items()):
        if "(text only)" in system:  # both runs identical: no fusion gain to test
            continue
        runs = {}
        for run, key in (("text", "f1_text"), ("multimodal", "f1_multimodal")):
            pred = st1.labels(folder, run)
            full = st1.metric(pred, np.ones(len(pred)))
            assert abs(full - logs[system][key]) < 1e-5, (system, run, full, logs[system][key])
            runs[run] = (full, np.array([st1.metric(pred, w[st1.cluster]) for w in weights]))
        st1_scores[system] = runs
        out["comparisons"].append(compare("ST1 fusion gain: " + system, runs["multimodal"][0], runs["text"][0],
                                          runs["multimodal"][1], runs["text"][1]))
    gains = {s: (r["multimodal"][0] - r["text"][0], r["multimodal"][1] - r["text"][1]) for s, r in st1_scores.items()}
    labse, me5 = [s for s in gains if "LaBSE + CLIP" in s], [s for s in gains if "mE5-base + CLIP" in s]
    if labse and me5:
        a, b = gains[me5[0]], gains[labse[0]]
        out["comparisons"].append(compare("ST1 gain(mE5+CLIP) - gain(LaBSE+CLIP)", a[0], b[0], a[1], b[1]))

    # ---- ST2
    st2 = ST2()
    logs = logged("st2")
    weights = rng.multinomial(len(st2.paintings), np.ones(len(st2.paintings)) / len(st2.paintings), size=B)
    train = common.shares(common.annotations(), "train")
    prior, overall = common.language_prior(train)
    systems = {
        "Predict 0.5": np.full(len(st2.triples), 0.5),
        "Copy the source": st2.source,
        "Target prior": st2.triples["target_language"].map(prior).fillna(overall).to_numpy(),
    }
    for system, folder in saved("st2").items():
        q = st2.predictions(pd.read_csv(os.path.join(folder, "predictions.csv")))
        full = st2.metric(q, np.ones(len(q)), None)
        assert abs(full - logs[system]["log_loss"]) < 1e-5, (system, full)
        systems[system] = q
    st2_scores = {}
    for system, q in systems.items():
        full = st2.metric(q, np.ones(len(q)), None)
        draws = np.array([st2.metric(q, w[st2.cluster], w) for w in weights])
        st2_scores[system] = (full, draws)
        out["singles"]["ST2 " + system] = summarise(full, draws)
    pairs = [("Copy the source", "Predict 0.5"), ("Target prior", "Predict 0.5"),
             ("ST2 source/prior blend (official baseline)", "Target prior"),
             ("ST2 per-pair calibration", "ST2 source/prior blend (official baseline)"),
             ("ST2 multi-source", "ST2 source/prior blend (official baseline)"),
             ("ST2 multi-source", "ST2 per-pair calibration"),
             ("ST2 multi-source + CLIP image", "ST2 multi-source")]
    for vlm in ("Qwen2.5-VL-7B", "Gemma 3 12B"):
        pairs += [("ST2 multi-source + persona " + vlm, "ST2 multi-source"),
                  ("ST2 multi-source + CLIP image + persona " + vlm, "ST2 multi-source + CLIP image")]
    for a, b in pairs:
        out["comparisons"].append(compare("ST2 log loss: {} vs {}".format(a, b), st2_scores[a][0], st2_scores[b][0],
                                          st2_scores[a][1], st2_scores[b][1], better="lower"))

    # ---- ST3
    st3 = ST3()
    logs = logged("st3")
    weights = rng.multinomial(len(st3.paintings), np.ones(len(st3.paintings)) / len(st3.paintings), size=B)
    st3_scores = {}
    for system, folder in saved("st3").items():
        q = st3.predictions(pd.read_csv(os.path.join(folder, "predictions.csv")))
        per = st3.per_painting_contrast(q)
        full_c, full_l = st3.contrast(per, np.ones(len(per))), st3.log_loss(q, np.ones(len(q)))
        assert abs(full_c - logs[system]["contrast"]) < 1e-5, (system, full_c)
        assert abs(full_l - logs[system]["log_loss"]) < 1e-5, (system, full_l)
        st3_scores[system] = {
            "contrast": (full_c, np.array([st3.contrast(per, w) for w in weights])),
            "log_loss": (full_l, np.array([st3.log_loss(q, w[st3.cluster]) for w in weights])),
        }
        out["singles"]["ST3 " + system + " (contrast)"] = summarise(*st3_scores[system]["contrast"])
    P, SC, LC = "ST3 language prior", "ST3 {}, shared weights", "ST3 {}, language-specific"
    clip, siglip, dino = "CLIP ViT-B/32", "SigLIP B/16", "DINOv2-B"
    contrast_pairs = [(SC.format(e), P) for e in (clip, siglip, dino)] + \
                     [(LC.format(e), SC.format(e)) for e in (clip, siglip, dino)] + \
                     [(LC.format(siglip), LC.format(clip)), (LC.format(clip), LC.format(dino)),
                      ("ST3 style + genre metadata, language-specific", P),
                      (LC.format(clip), "ST3 style + genre metadata, language-specific"),
                      ("ST3 nearest training paintings (CLIP)", P)]
    persona = ["ST3 prior + persona {} ({})".format(vlm, v) for vlm in ("Qwen2.5-VL-7B", "Gemma 3 12B")
               for v in ("shared", "by language", "contrast")]
    contrast_pairs += [(s, P) for s in persona] + [(s, LC.format(clip)) for s in persona]
    for a, b in contrast_pairs:
        out["comparisons"].append(compare("ST3 contrast: {} vs {}".format(a, b), st3_scores[a]["contrast"][0],
                                          st3_scores[b]["contrast"][0], st3_scores[a]["contrast"][1],
                                          st3_scores[b]["contrast"][1]))
    for a, b in [(SC.format(clip), P), (LC.format(clip), SC.format(clip))] + [(s, P) for s in persona]:
        out["comparisons"].append(compare("ST3 log loss: {} vs {}".format(a, b), st3_scores[a]["log_loss"][0],
                                          st3_scores[b]["log_loss"][0], st3_scores[a]["log_loss"][1],
                                          st3_scores[b]["log_loss"][1], better="lower"))

    with open(os.path.join(common.RESULTS, "bootstrap.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    lines = ["# Paired bootstrap over dev paintings (B = {}, seed {})".format(B, SEED), "",
             "| Comparison | Difference | 95% CI | one-sided p |", "|---|---|---|---|"]
    for c in out["comparisons"]:
        lines.append("| {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {:.3f} |".format(
            c["comparison"], c["difference"], c["ci"][0], c["ci"][1], c["p_one_sided"]))
    lines += ["", "| System | Estimate | 95% CI |", "|---|---|---|"]
    for name, s in out["singles"].items():
        lines.append("| {} | {:.3f} | [{:.3f}, {:.3f}] |".format(name, s["estimate"], *s["ci"]))
    with open(os.path.join(common.RESULTS, "bootstrap.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

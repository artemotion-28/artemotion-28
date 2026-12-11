"""
Does cross-language divergence follow linguistic or geographic distance?

For each language pair, over public (train+val) paintings where both have at
least five annotators, we estimate the squared difference of their TRUE
positive rates, removing the five-annotator sampling noise:

  total     mean[(p_a - p_b)^2] - mean[v_a + v_b],   v = p(1-p)/(n-1)
            (unbiased: E[(p^_a - p^_b)^2] = (p_a - p_b)^2 + Var_a + Var_b)
  offset    (mean p_a - mean p_b)^2: one language is simply more positive
  specific  total - offset: the languages react differently to particular paintings

These are correlated (Spearman) with URIEL distances (lang2vec; cosine distance
between feature vectors, as in URIEL's own distances) and with "same region".
Pairs share languages, so significance comes from a Mantel test: language
labels permuted 10,000 times.

Writes results/language_distance.md and .json.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common

MIN_SHARED = 30
PERMUTATIONS = 10000
SEED = 0

# ISO 639-3 codes in URIEL. Emakhuwa (vmw) is absent; Makhuwa-Meetto (mgh) stands in.
ISO = {"Arabic": "arb", "Burmese": "mya", "Chinese": "cmn", "Darija": "ary", "Emakhuwa": "mgh",
       "English": "eng", "Hausa": "hau", "Hindi": "hin", "Igbo": "ibo", "Indonesian": "ind",
       "IsiZulu": "zul", "Kinyarwanda": "kin", "Korean": "kor", "Kyrgyz": "kir", "Malay": "zsm",
       "Setswana": "tsn", "Swahili": "swh", "Tagalog": "tgl", "Tamil": "tam", "Thai": "tha",
       "Turkish": "tur", "Urdu": "urd", "Uzbek": "uzn", "Vietnamese": "vie", "Yoruba": "yor",
       "IsiXhosa": "xho", "Kazakh": "kaz", "IsiNdebele": "nbl"}
REGION = {"Hausa": "W Africa", "Igbo": "W Africa", "Yoruba": "W Africa", "Swahili": "E Africa",
          "Kinyarwanda": "E Africa", "Emakhuwa": "E Africa", "IsiZulu": "S Africa", "IsiXhosa": "S Africa",
          "Setswana": "S Africa", "IsiNdebele": "S Africa", "Darija": "N Africa", "Arabic": "W Asia",
          "Turkish": "W Asia", "Hindi": "S Asia", "Tamil": "S Asia", "Urdu": "S Asia", "Kazakh": "C Asia",
          "Kyrgyz": "C Asia", "Uzbek": "C Asia", "Burmese": "SE Asia", "Indonesian": "SE Asia",
          "Malay": "SE Asia", "Tagalog": "SE Asia", "Thai": "SE Asia", "Vietnamese": "SE Asia",
          "Chinese": "E Asia", "Korean": "E Asia", "English": "Other"}
DISTANCES = {"geographic": "geo", "genetic": "fam", "syntactic": "syntax_knn",
             "phonological": "phonology_knn", "inventory": "inventory_knn"}


def pair_divergence(shares):
    wide_p = shares.pivot(index="painting", columns="language", values="p")
    wide_v = shares.assign(v=shares["p"] * (1 - shares["p"]) / (shares["n"] - 1)).pivot(
        index="painting", columns="language", values="v")
    rows = []
    for a, b in itertools.combinations(sorted(wide_p.columns), 2):
        both = wide_p[a].notna() & wide_p[b].notna()
        m = int(both.sum())
        if m < MIN_SHARED:
            continue
        pa, pb = wide_p.loc[both, a].to_numpy(), wide_p.loc[both, b].to_numpy()
        noise = np.mean(wide_v.loc[both, a] + wide_v.loc[both, b])
        total = np.mean((pa - pb) ** 2) - noise
        offset = (pa.mean() - pb.mean()) ** 2
        rows.append({"a": a, "b": b, "paintings": m, "total": total, "offset": offset, "specific": total - offset,
                     "raw_msd": float(np.mean((pa - pb) ** 2)), "noise": float(noise)})
    return pd.DataFrame(rows)


def uriel_distance(languages):
    import lang2vec.lang2vec as l2v
    codes = [ISO[l] for l in languages]
    out = {}
    for name, feature_set in DISTANCES.items():
        features = l2v.get_features(codes, feature_set)
        vec = {l: np.array([np.nan if x == "--" else float(x) for x in features[ISO[l]]]) for l in languages}
        matrix = np.zeros((len(languages), len(languages)))
        for i, a in enumerate(languages):
            for j, b in enumerate(languages):
                ok = ~np.isnan(vec[a]) & ~np.isnan(vec[b])
                x, y = vec[a][ok], vec[b][ok]
                denom = np.linalg.norm(x) * np.linalg.norm(y)
                matrix[i, j] = 1 - (x @ y) / denom if denom > 0 else np.nan
        out[name] = matrix
    out["different region"] = np.array([[float(REGION[a] != REGION[b]) for b in languages] for a in languages])
    return out


def mantel(pairs, index, matrix, column, rng):
    i = pairs["a"].map(index).to_numpy()
    j = pairs["b"].map(index).to_numpy()
    y = pairs[column].to_numpy()
    observed = spearmanr(y, matrix[i, j]).correlation
    hits = 0
    for _ in range(PERMUTATIONS):
        perm = rng.permutation(len(index))
        hits += spearmanr(y, matrix[perm[i], perm[j]]).correlation >= observed
    return float(observed), float((hits + 1) / (PERMUTATIONS + 1))


def main():
    rng = np.random.default_rng(SEED)
    df = common.annotations()
    shares = pd.concat([common.shares(df, "train"), common.shares(df, "val")])
    pairs = pair_divergence(shares)
    languages = sorted(set(pairs["a"]) | set(pairs["b"]))
    index = {l: k for k, l in enumerate(languages)}
    distances = uriel_distance(languages)

    results = []
    for name, matrix in distances.items():
        for column in ("total", "offset", "specific"):
            rho, p = mantel(pairs, index, matrix, column, rng)
            results.append({"distance": name, "divergence": column, "spearman": rho, "mantel_p": p})
            print(results[-1], flush=True)

    noise_share = float(pairs["noise"].sum() / pairs["raw_msd"].sum())
    specific_share = float(pairs["specific"].sum() / pairs["total"].sum())
    same = pairs.apply(lambda r: REGION[r["a"]] == REGION[r["b"]], axis=1)
    summary = {"languages": len(languages), "pairs": len(pairs), "median_shared_paintings": float(pairs["paintings"].median()),
               "noise_share_of_raw_msd": noise_share, "specific_share_of_total": specific_share,
               "specific_same_region_mean": float(pairs.loc[same, "specific"].mean()),
               "specific_cross_region_mean": float(pairs.loc[~same, "specific"].mean()),
               "same_region_pairs": int(same.sum())}
    ranked = pairs.sort_values("specific")
    out = {"summary": summary, "mantel": results,
           "least_divergent": ranked.head(8)[["a", "b", "paintings", "specific", "offset"]].to_dict("records"),
           "most_divergent": ranked.tail(8)[["a", "b", "paintings", "specific", "offset"]].to_dict("records")}
    pairs.to_csv(os.path.join(common.RESULTS, "language_pair_divergence.csv"), index=False)
    with open(os.path.join(common.RESULTS, "language_distance.json"), "w") as handle:
        json.dump(out, handle, indent=1)

    lines = ["# Cross-language divergence vs. language distance (train+val, >= {} shared paintings)".format(MIN_SHARED), "",
             "{languages} languages, {pairs} pairs, median {median_shared_paintings:.0f} shared paintings per pair.".format(**summary),
             "Sampling noise is {:.0%} of the raw mean squared difference; painting-specific divergence is {:.0%} of the noise-corrected total.".format(
                 noise_share, specific_share),
             "Painting-specific divergence: same region {:.4f} ({} pairs), different region {:.4f}.".format(
                 summary["specific_same_region_mean"], summary["same_region_pairs"], summary["specific_cross_region_mean"]),
             "", "| Distance | Divergence | Spearman | Mantel p (one-sided) |", "|---|---|---|---|"]
    lines += ["| {distance} | {divergence} | {spearman:+.3f} | {mantel_p:.4f} |".format(**r) for r in results]
    lines += ["", "Least divergent (painting-specific):"]
    lines += ["- {a}–{b}: {specific:.4f} (offset {offset:.4f}, {paintings} paintings)".format(**r) for r in out["least_divergent"]]
    lines += ["", "Most divergent (painting-specific):"]
    lines += ["- {a}–{b}: {specific:.4f} (offset {offset:.4f}, {paintings} paintings)".format(**r) for r in out["most_divergent"]]
    with open(os.path.join(common.RESULTS, "language_distance.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

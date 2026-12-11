"""
How much of the ST2 "copy the source" error is annotator sampling noise, and
why JSD against an observed share is not a proper score.

1. Null of no cultural difference. For each dev triple, assume source and target
   share one true rate (their pooled share). Compute, exactly (summing over all
   binomial outcomes), the expected JSD and log loss of copying the source share,
   aggregated like the official scorer. Compare with the observed values.

2. Propriety. For a true rate p and five annotators, find the prediction q that
   minimises expected JSD against the observed share, and expected log loss.
   Log loss is minimised at q = p; JSD is not.

Writes results/jsd_noise.md and .json.
"""
import importlib.util
import json
import os
from math import comb

import numpy as np
import pandas as pd

import common

spec = importlib.util.spec_from_file_location("st2_scorer", os.path.join(common.SCORERS, "st2", "scoring.py"))
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def binom(n, p):
    return np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def aggregate(values, triples):
    by_pair, paintings_of = {}, {}
    for (painting, source, target), value in zip(triples, values):
        by_pair.setdefault((source, target), []).append(value)
        paintings_of.setdefault(target, set()).add(painting)
    return scorer.hierarchical(by_pair, paintings_of)[0]


def main():
    ref = pd.read_csv(os.path.join(common.DEV_REFERENCE["st2"], "reference.csv")).set_index(["painting", "language"])
    triples = [t for t in pd.read_csv(os.path.join(common.DEV_REFERENCE["st2"], "triples.csv")).itertuples(index=False, name=None)
               if (t[0], t[1]) in ref.index and (t[0], t[2]) in ref.index]
    observed_jsd, observed_loss, null_jsd, null_loss = [], [], [], []
    for painting, source, target in triples:
        ks, ns = int(ref.loc[(painting, source), "n_positive"]), int(ref.loc[(painting, source), "n_annotators"])
        kt, nt = int(ref.loc[(painting, target), "n_positive"]), int(ref.loc[(painting, target), "n_annotators"])
        observed_jsd.append(scorer.jensen_shannon(ks / ns, kt / nt))
        observed_loss.append(scorer.log_loss(ks / ns, kt, nt))
        p = (ks + kt) / (ns + nt)
        ws, wt = binom(ns, p), binom(nt, p)
        null_jsd.append(sum(ws[i] * wt[j] * scorer.jensen_shannon(i / ns, j / nt)
                            for i in range(ns + 1) for j in range(nt + 1)))
        null_loss.append(sum(ws[i] * wt[j] * scorer.log_loss(i / ns, j, nt)
                             for i in range(ns + 1) for j in range(nt + 1)))
    noise = {
        "copy_jsd_observed": aggregate(observed_jsd, triples),
        "copy_jsd_null": aggregate(null_jsd, triples),
        "copy_logloss_observed": aggregate(observed_loss, triples),
        "copy_logloss_null": aggregate(null_loss, triples),
        "triples": len(triples),
    }

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    propriety = []
    for p in (0.6, 0.7, 0.8, 0.9):
        w = binom(5, p)
        jsd = [sum(w[k] * scorer.jensen_shannon(q, k / 5) for k in range(6)) for q in grid]
        loss = [sum(w[k] * scorer.log_loss(q, k, 5) for k in range(6)) for q in grid]
        propriety.append({"true_rate": p, "argmin_expected_jsd": float(grid[int(np.argmin(jsd))]),
                          "argmin_expected_logloss": float(grid[int(np.argmin(loss))]),
                          "expected_jsd_at_true_rate": float(jsd[int(np.where(grid == p)[0][0])]),
                          "expected_jsd_at_argmin": float(min(jsd))})

    out = {"noise": noise, "propriety": propriety}
    with open(os.path.join(common.RESULTS, "jsd_noise.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    lines = ["# ST2: sampling noise in copy-the-source, and propriety (dev, {} triples)".format(noise["triples"]), "",
             "| Copy the source | Observed | Expected with no cultural difference | Share explained by noise |",
             "|---|---|---|---|",
             "| JSD | {:.3f} | {:.3f} | {:.0%} |".format(noise["copy_jsd_observed"], noise["copy_jsd_null"],
                                                     noise["copy_jsd_null"] / noise["copy_jsd_observed"]),
             "| Log loss (bits) | {:.3f} | {:.3f} | {:.0%} |".format(noise["copy_logloss_observed"], noise["copy_logloss_null"],
                                                                 noise["copy_logloss_null"] / noise["copy_logloss_observed"]),
             "", "| True rate (5 annotators) | q minimising expected JSD | q minimising expected log loss |", "|---|---|---|"]
    lines += ["| {} | {} | {} |".format(r["true_rate"], r["argmin_expected_jsd"], r["argmin_expected_logloss"]) for r in propriety]
    with open(os.path.join(common.RESULTS, "jsd_noise.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

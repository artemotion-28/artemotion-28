"""
Noise ceilings on the development data.

Most (painting, language) targets come from five annotators, so even a system
that knew each pair's true positive rate could not reach zero loss or perfect
contrast. Each pair's true rate gets a beta posterior from a per-language beta
prior fitted on the training shares and the pair's own counts. In each Monte
Carlo draw, true rates are sampled from these posteriors, and we compute:

  ST2: the log loss of predicting the true rate, i.e. its clipped binary
       entropy, aggregated like the official scorer;
  ST3: the contrast between the true rates and five-annotator samples drawn
       from them;
  ST1: how often two annotators of the same painting and language chose the
       same emotion, against chance agreement from the label distribution.

These are model-based estimates: a different prior moves them somewhat.
"""
import collections
import itertools

import numpy as np
import pandas as pd

import common

EPSILON = 0.01
MIN_ELIGIBLE_PAIRS = 5
MIN_TARGET_PAINTINGS = 3
SIMULATIONS = 500


def beta_prior(train_shares):
    """Method-of-moments beta prior per language from the training shares."""
    priors = {}
    for language, rows in train_shares.groupby("language"):
        mean = rows["p"].mean()
        # Remove the binomial share of the variance before matching moments.
        var = max(rows["p"].var() - (mean * (1 - mean) / rows["n"]).mean(), 1e-4)
        strength = max(mean * (1 - mean) / var - 1, 1.0)
        priors[language] = (mean * strength, (1 - mean) * strength)
    return priors


def posterior(dev_shares, priors, fallback):
    """Beta posterior parameters of each pair's true rate."""
    a = dev_shares["language"].map(lambda l: priors.get(l, fallback)[0])
    b = dev_shares["language"].map(lambda l: priors.get(l, fallback)[1])
    return dev_shares["k"] + a, dev_shares["n"] - dev_shares["k"] + b


def entropy_bits(p):
    q = np.clip(p, EPSILON, 1 - EPSILON)
    return -(p * np.log2(q) + (1 - p) * np.log2(1 - q))


def st2_floor(dev_shares, true):
    triples = pd.read_csv(f"{common.DEV_REFERENCE['st2']}/triples.csv")
    loss = dict(zip(zip(dev_shares["painting"], dev_shares["language"]), entropy_bits(true)))
    by_pair = collections.defaultdict(list)
    paintings = collections.defaultdict(set)
    for painting, source, target in triples.itertuples(index=False):
        by_pair[(source, target)].append(loss[(painting, target)])
        paintings[target].add(painting)
    by_target = collections.defaultdict(list)
    for (_, target), values in by_pair.items():
        by_target[target].append(np.mean(values))
    per_target = [np.mean(v) for t, v in by_target.items()
                  if len(v) >= MIN_ELIGIBLE_PAIRS and len(paintings[t]) >= MIN_TARGET_PAINTINGS]
    return float(np.mean(per_target)), len(per_target)


def st3_contrast(dev_shares, true, rng):
    values = []
    for _, index in dev_shares.groupby("painting").groups.items():
        if len(index) < 3:
            continue
        n = dev_shares.loc[index, "n"].to_numpy()
        observed = rng.binomial(n, true[index]) / n
        if np.ptp(observed) == 0:
            continue
        values.append(np.corrcoef(true[index], observed)[0, 1])
    return np.mean(values)


def st1_agreement(df):
    rows = df[(df["split"] == "train") & df["emotion"].isin(common.EMOTIONS)]
    agree = total = 0
    for _, labels in rows.groupby(["painting", "language"])["emotion"]:
        labels = labels.tolist()
        for x, y in itertools.combinations(labels, 2):
            agree += x == y
            total += 1
    freq = rows["emotion"].value_counts(normalize=True)
    return agree / total, float((freq ** 2).sum()), total


def main():
    rng = np.random.default_rng(0)
    df = common.annotations()
    train, dev = common.shares(df, "train"), common.shares(df, "val")
    priors = beta_prior(train)
    pooled = (train["p"].mean() * 2, (1 - train["p"].mean()) * 2)
    a, b = posterior(dev, priors, pooled)
    floors, contrasts = [], []
    for _ in range(SIMULATIONS):
        true = rng.beta(a.to_numpy(), b.to_numpy())
        floor, targets = st2_floor(dev, true)
        floors.append(floor)
        contrasts.append(st3_contrast(dev, true, rng))
    print("prior strength a+b per language: median {:.1f}, range {:.1f}-{:.1f}".format(
        *np.percentile([x + y for x, y in priors.values()], [50, 0, 100])))
    print("ST2 log-loss floor (dev, {} targets): {:.3f} bits [{:.3f}, {:.3f}]".format(
        targets, np.mean(floors), *np.percentile(floors, [2.5, 97.5])))
    print("ST3 contrast ceiling (dev): {:.3f} [{:.3f}, {:.3f}]".format(
        np.mean(contrasts), *np.percentile(contrasts, [2.5, 97.5])))
    agreement, chance, pairs = st1_agreement(df)
    print("ST1 annotator agreement (train, same painting and language): {:.3f} "
          "vs chance {:.3f}, over {:,} annotator pairs".format(agreement, chance, pairs))


if __name__ == "__main__":
    main()

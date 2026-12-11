#!/usr/bin/env python3
"""
SemEval 2027 Task 12 (ArtEmotion-28) -- Subtask 1 scoring program.

Cross-Cultural Emotion Prediction.

Participants submit BOTH runs in one archive:
    predictions_text.csv        id,label     (text-only run)
    predictions_multimodal.csv  id,label     (vision + text run)

Reference data:
    reference.csv               id,language,label,role,pair

Labels are the eight emotion categories: amusement, awe, contentment,
excitement, anger, disgust, fear, sadness.

`role` is "real" or "decoy". A decoy repeats a real instance's caption with a
different painting's image; participants are not told which rows are decoys.
Every score is computed on real rows only, except the image check, which
compares the multimodal run on each real row and its decoy. Of the pairs where
exactly one of the two is labelled correctly, a system that uses the image gets
the real row right more often; one that ignores the image gets either right
equally often, whatever randomness it adds. The run passes if real-right pairs
outnumber decoy-right pairs significantly (one-sided McNemar test,
p < IMAGE_CHECK_ALPHA). Image reliance, macro-F1 on real rows minus on decoys,
is reported alongside.

`pair` links each real row to its decoy. The two differ only in the image, so an
honest text-only run predicts them identically; text consistency is the share of
pairs where it does.

Primary ranking metric is the macro-averaged-across-languages macro-F1 of the
MULTIMODAL run, over languages with at least MIN_CAPTIONS real captions. We also report the text-only score and the fusion delta, since
the whole point of the subtask is measuring what the image actually contributes.

Pure standard library: no numpy/sklearn, so this runs on any Codabench image.
"""
import csv
import json
import math
import os
import sys

EMOTIONS = (
    "amusement",
    "awe",
    "contentment",
    "excitement",
    "anger",
    "disgust",
    "fear",
    "sadness",
)
EMOTION_INDEX = {name: i for i, name in enumerate(EMOTIONS)}

TEXT_RUN = "predictions_text.csv"
MULTI_RUN = "predictions_multimodal.csv"
REFERENCE = "reference.csv"

IMAGE_CHECK_ALPHA = 0.05

# A language enters the macro-averages only with at least this many real
# captions; with fewer, a couple of guesses swing its F1 by tens of points.
# Smaller languages are still scored and shown, unranked, in the detailed results.
MIN_CAPTIONS = 50


def fail(message):
    """Abort with a message participants will actually see in their logs."""
    print("ERROR: {}".format(message), file=sys.stderr)
    sys.exit(1)


def normalize_label(raw, context):
    token = str(raw).strip().lower()
    if token in EMOTION_INDEX:
        return EMOTION_INDEX[token]
    fail(
        "unrecognised label {!r} in {}. Expected one of: {}.".format(
            raw, context, ", ".join(EMOTIONS)
        )
    )


def find_file(root, filename):
    """Locate filename anywhere under root; participants often zip a subfolder."""
    direct = os.path.join(root, filename)
    if os.path.isfile(direct):
        return direct
    for dirpath, _dirnames, filenames in os.walk(root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def read_reference(path):
    gold = {}
    language_of = {}
    decoys = set()
    pairs = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["id"].strip()
            gold[key] = normalize_label(row["label"], "reference data")
            language_of[key] = row["language"].strip()
            role = (row.get("role") or "real").strip()
            if role not in ("real", "decoy"):
                fail("reference data has unknown role {!r}".format(role))
            if role == "decoy":
                decoys.add(key)
            pair = (row.get("pair") or "").strip()
            if pair:
                pairs.setdefault(pair, []).append(key)
    if not gold:
        fail("reference data is empty")
    pairs = [ids for ids in pairs.values() if len(ids) == 2]
    return gold, language_of, decoys, pairs


def read_predictions(path, expected_ids, run_name):
    predictions = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail("{} is empty".format(run_name))
        fields = {name.strip().lower() for name in reader.fieldnames}
        if "id" not in fields or "label" not in fields:
            fail(
                "{} must have header 'id,label' (found: {})".format(
                    run_name, ",".join(reader.fieldnames)
                )
            )
        for row in reader:
            normalized = {k.strip().lower(): v for k, v in row.items() if k}
            key = str(normalized["id"]).strip()
            predictions[key] = normalize_label(normalized["label"], run_name)

    missing = expected_ids - set(predictions)
    if missing:
        sample = sorted(missing)[:5]
        fail(
            "{} is missing {} of {} required ids (e.g. {})".format(
                run_name, len(missing), len(expected_ids), ", ".join(sample)
            )
        )
    return predictions


def macro_f1(pairs):
    """
    Macro-F1 over the emotion classes present in the gold labels, for a list of
    (gold, pred).

    A class absent from a language's gold labels is skipped whether or not it was
    predicted. Scoring it only when predicted would make never predicting rare
    emotions the safe strategy. Wrongly predicting an absent class still costs
    recall on the instance's true class.
    """
    scores = []
    present = {gold for gold, _pred in pairs}
    for target in range(len(EMOTIONS)):
        if target not in present:
            continue
        tp = sum(1 for gold, pred in pairs if gold == target and pred == target)
        fp = sum(1 for gold, pred in pairs if gold != target and pred == target)
        fn = sum(1 for gold, pred in pairs if gold == target and pred != target)
        if tp == 0:
            scores.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores) if scores else 0.0


def weighted_f1(pairs):
    """F1 weighted by class support."""
    total = len(pairs)
    if total == 0:
        return 0.0
    weighted = 0.0
    for target in range(len(EMOTIONS)):
        support = sum(1 for gold, _pred in pairs if gold == target)
        if support == 0:
            continue
        tp = sum(1 for gold, pred in pairs if gold == target and pred == target)
        fp = sum(1 for gold, pred in pairs if gold != target and pred == target)
        fn = sum(1 for gold, pred in pairs if gold == target and pred != target)
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        weighted += (support / total) * (2 * precision * recall / (precision + recall))
    return weighted


def score_run(predictions, gold, language_of, ranked):
    """Per-language macro-F1, then macro-average across the ranked languages."""
    by_language = {}
    for key, gold_label in gold.items():
        by_language.setdefault(language_of[key], []).append(
            (gold_label, predictions[key])
        )

    per_language = {
        language: macro_f1(pairs) for language, pairs in sorted(by_language.items())
    }
    all_pairs = [pair for pairs in by_language.values() for pair in pairs]
    accuracy = sum(1 for gold_label, pred in all_pairs if gold_label == pred) / len(
        all_pairs
    )
    counted = [score for language, score in per_language.items() if language in ranked]
    return {
        "macro_f1": sum(counted) / len(counted),
        "weighted_f1": weighted_f1(all_pairs),
        "accuracy": accuracy,
        "per_language": per_language,
    }


def mcnemar_p(real_only, decoy_only):
    """One-sided p-value that real rows are right more often than their decoys."""
    n = real_only + decoy_only
    if n == 0:
        return 1.0
    if n <= 50:  # exact binomial tail
        return sum(math.comb(n, k) for k in range(real_only, n + 1)) / 2.0 ** n
    z = (real_only - decoy_only - 1) / math.sqrt(n)  # continuity-corrected
    return 0.5 * math.erfc(z / math.sqrt(2))


def render_detailed_results(text, multi, ranked, output_dir):
    """Per-language breakdown, shown on the submission's detailed results tab."""
    rows = []
    for language in sorted(multi["per_language"]):
        text_score = text["per_language"].get(language, 0.0)
        multi_score = multi["per_language"][language]
        delta = multi_score - text_score
        colour = "#2e7d32" if delta > 0 else "#c62828"
        name = language if language in ranked else language + " (unranked)"
        rows.append(
            "<tr><td>{}</td><td>{:.4f}</td><td>{:.4f}</td>"
            '<td style="color:{}">{:+.4f}</td></tr>'.format(
                name, text_score, multi_score, colour, delta
            )
        )

    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Per-language results</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; color: #333; }}
table {{ border-collapse: collapse; width: 100%; max-width: 720px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f5f5f5; }}
td:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
caption {{ text-align: left; font-weight: 600; margin-bottom: 0.75em; }}
</style></head><body>
<table>
<caption>Per-language macro-F1 &mdash; text-only vs. multimodal. Languages with
fewer than {} captions are unranked: shown here, left out of the averages.</caption>
<thead><tr><th>Language</th><th>Text-only</th><th>Multimodal</th><th>&Delta;Fusion</th></tr></thead>
<tbody>{}</tbody>
</table>
</body></html>""".format(
        MIN_CAPTIONS, "".join(rows)
    )

    with open(
        os.path.join(output_dir, "detailed_results.html"), "w", encoding="utf-8"
    ) as handle:
        handle.write(html)


def main():
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "/app/input"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "/app/output"

    submission_dir = os.path.join(input_dir, "res")
    reference_dir = os.path.join(input_dir, "ref")
    if not os.path.isdir(submission_dir):
        submission_dir = input_dir
    if not os.path.isdir(reference_dir):
        reference_dir = input_dir
    os.makedirs(output_dir, exist_ok=True)

    reference_path = find_file(reference_dir, REFERENCE)
    if reference_path is None:
        fail("could not find {} in the reference data".format(REFERENCE))
    all_gold, language_of, decoys, pairs = read_reference(reference_path)
    expected_ids = set(all_gold)
    gold = {key: label for key, label in all_gold.items() if key not in decoys}
    decoy_gold = {key: all_gold[key] for key in decoys}

    text_path = find_file(submission_dir, TEXT_RUN)
    multi_path = find_file(submission_dir, MULTI_RUN)
    if text_path is None or multi_path is None:
        fail(
            "submission must contain BOTH {} and {}. Subtask 1 requires a "
            "text-only run and a multimodal run.".format(TEXT_RUN, MULTI_RUN)
        )

    text_predictions = read_predictions(text_path, expected_ids, TEXT_RUN)
    multi_predictions = read_predictions(multi_path, expected_ids, MULTI_RUN)

    sizes = {}
    for key in gold:
        sizes[language_of[key]] = sizes.get(language_of[key], 0) + 1
    ranked = {language for language, size in sizes.items() if size >= MIN_CAPTIONS}
    if not ranked:
        fail("no language has the minimum of {} captions".format(MIN_CAPTIONS))

    text = score_run(text_predictions, gold, language_of, ranked)
    multi = score_run(multi_predictions, gold, language_of, ranked)

    # Flag runs where the "multimodal" system is indistinguishable from the
    # text-only one -- the subtask requires it to genuinely use the image.
    identical = sum(1 for key in gold if text_predictions[key] == multi_predictions[key])
    agreement = identical / len(gold)

    scores = {
        "f1_multimodal": round(multi["macro_f1"], 6),
        "f1_text": round(text["macro_f1"], 6),
        "delta_fusion": round(multi["macro_f1"] - text["macro_f1"], 6),
        "f1_weighted_multimodal": round(multi["weighted_f1"], 6),
        "accuracy_multimodal": round(multi["accuracy"], 6),
        "run_agreement": round(agreement, 6),
    }

    # Image check: the same multimodal system on captions paired with the wrong
    # painting. Among pairs with exactly one row right, the real row must win
    # significantly more often than the decoy.
    reliance = None
    image_p = None
    if decoy_gold:
        shuffled = score_run(multi_predictions, decoy_gold, language_of, ranked)
        reliance = multi["macro_f1"] - shuffled["macro_f1"]
        scores["f1_multimodal_shuffled"] = round(shuffled["macro_f1"], 6)
        scores["image_reliance"] = round(reliance, 6)
        real_only = decoy_only = 0
        for a, b in pairs:
            real, decoy = (b, a) if a in decoys else (a, b)
            real_right = multi_predictions[real] == all_gold[real]
            decoy_right = multi_predictions[decoy] == all_gold[decoy]
            real_only += real_right and not decoy_right
            decoy_only += decoy_right and not real_right
        image_p = mcnemar_p(real_only, decoy_only)
        scores["image_check_p"] = round(image_p, 6)

    # Text check: a real row and its decoy differ only in the image, so a
    # text-only run that never sees the image predicts both the same way.
    consistency = None
    if pairs:
        same = sum(1 for a, b in pairs if text_predictions[a] == text_predictions[b])
        consistency = same / len(pairs)
        scores["text_consistency"] = round(consistency, 6)

    with open(os.path.join(output_dir, "scores.json"), "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)

    render_detailed_results(text, multi, ranked, output_dir)

    print("Scored {} instances (+{} decoys) across {} languages, {} ranked".format(
        len(gold), len(decoy_gold), len(multi["per_language"]), len(ranked)
    ))
    for name, value in scores.items():
        print("  {}: {}".format(name, value))
    if reliance is None:
        print("NOTE: reference data has no decoy rows, so the image check was not "
              "run. Build reference data with make_data.build_st1.")
    elif image_p >= IMAGE_CHECK_ALPHA:
        print(
            "WARNING: your multimodal run fails the image check: it is not "
            "significantly better on captions with the right image than with the "
            "wrong one (p = {:.3g}; must be below {}). Multimodal runs that do not "
            "condition on the image are excluded from the multimodal "
            "leaderboard.".format(image_p, IMAGE_CHECK_ALPHA)
        )
    if consistency is not None and consistency < 0.99:
        print(
            "WARNING: your text-only run predicts differently for identical "
            "captions on {:.2%} of them (text consistency {:.4f}). A text-only run "
            "must not use the image; runs below 0.99 are excluded from the "
            "text-only results.".format(1 - consistency, consistency)
        )
    if agreement > 0.99:
        print(
            "WARNING: the two runs agree on {:.2%} of instances. Multimodal runs "
            "that do not measurably condition on the image are excluded from the "
            "multimodal leaderboard.".format(agreement)
        )


if __name__ == "__main__":
    main()

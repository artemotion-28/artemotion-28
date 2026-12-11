#!/usr/bin/env python3
"""
SemEval 2027 Task 12 (ArtEmotion-28) -- Subtask 3 scoring program.

Image-Only Cross-Cultural Sentiment Prediction.

Given only an artwork image and a target language, predict the proportion of
that language's annotators who respond positively.

Submission:
    predictions.csv   painting,language,p_positive

Reference data:
    reference.csv     painting,language,p_positive,n_annotators,n_positive

Primary metric is within-painting cultural contrast (higher is better): for
each painting with at least MIN_LANGUAGES scored languages, the Pearson
correlation between predicted and observed p_positive across that painting's
languages, averaged over paintings. It asks whether a system knows which
cultures read the SAME image more positively than others. How positive a
painting is overall cancels out, so a system that predicts the same value for
every language of a painting scores 0 on it. Paintings whose observed values
are identical across languages are skipped, since no ordering exists to get
right.

Contrast ignores the level of the predictions, so log loss is reported too (not
ranked): the negative log-likelihood, in bits per annotator, of the observed
annotator counts under the predicted p_positive, clipped to [EPSILON,
1 - EPSILON]. It is averaged per language, then macro-averaged across languages
with at least MIN_LANGUAGE_PAIRS evaluation pairs.

Pure standard library: no numpy/scipy, so this runs on any Codabench image.
"""
import csv
import json
import math
import os
import sys

PREDICTIONS = "predictions.csv"
REFERENCE = "reference.csv"

MIN_LANGUAGES = 3
MIN_LANGUAGE_PAIRS = 20
EPSILON = 0.01


def fail(message):
    print("ERROR: {}".format(message), file=sys.stderr)
    sys.exit(1)


def find_file(root, filename):
    direct = os.path.join(root, filename)
    if os.path.isfile(direct):
        return direct
    for dirpath, _dirnames, filenames in os.walk(root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def log_loss(predicted, n_positive, n_annotators):
    """Negative log-likelihood of the annotator counts, in bits per annotator."""
    q = min(1.0 - EPSILON, max(EPSILON, predicted))
    n_negative = n_annotators - n_positive
    return -(n_positive * math.log(q, 2) + n_negative * math.log(1.0 - q, 2)) / n_annotators


def pearson(xs, ys):
    """Pearson correlation; 0 when the predictions do not vary."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return 0.0
    return covariance / math.sqrt(var_x * var_y)


def parse_probability(raw, context):
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        fail("could not parse {!r} as a probability in {}".format(raw, context))
    if not 0.0 <= value <= 1.0:
        fail("probability {} out of range [0,1] in {}".format(value, context))
    return value


def read_reference(path):
    """(painting, language) -> (p_positive, n_positive, n_annotators)."""
    gold = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["painting"].strip(), row["language"].strip())
            try:
                n_annotators = int(row["n_annotators"])
                n_positive = int(row["n_positive"])
            except (KeyError, TypeError, ValueError):
                fail("reference data needs integer n_annotators and n_positive columns")
            gold[key] = (
                parse_probability(row["p_positive"], "reference data"),
                n_positive,
                n_annotators,
            )
    if not gold:
        fail("reference data is empty")
    return gold


def read_predictions(path, required):
    predictions = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail("{} is empty".format(PREDICTIONS))
        fields = {name.strip().lower() for name in reader.fieldnames}
        if not {"painting", "language", "p_positive"}.issubset(fields):
            fail(
                "{} must have header 'painting,language,p_positive' "
                "(found: {})".format(PREDICTIONS, ",".join(reader.fieldnames))
            )
        for row in reader:
            normalized = {k.strip().lower(): v for k, v in row.items() if k}
            key = (normalized["painting"].strip(), normalized["language"].strip())
            if key in predictions:
                fail("{} lists {} more than once".format(PREDICTIONS, "/".join(key)))
            predictions[key] = parse_probability(normalized["p_positive"], PREDICTIONS)

    missing = set(required) - set(predictions)
    if missing:
        sample = ["/".join(item) for item in sorted(missing)[:3]]
        fail(
            "{} is missing {} of {} required (painting, language) pairs "
            "(e.g. {})".format(PREDICTIONS, len(missing), len(required), "; ".join(sample))
        )
    return predictions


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
        fail("reference data must contain {}".format(REFERENCE))
    gold = read_reference(reference_path)

    predictions_path = find_file(submission_dir, PREDICTIONS)
    if predictions_path is None:
        fail("submission must contain {}".format(PREDICTIONS))
    predictions = read_predictions(predictions_path, gold)

    # Within-painting cultural contrast.
    by_painting = {}
    for (painting, language) in gold:
        by_painting.setdefault(painting, []).append(language)
    contrasts = []
    for painting, languages in sorted(by_painting.items()):
        if len(languages) < MIN_LANGUAGES:
            continue
        observed = [gold[(painting, l)][0] for l in languages]
        if max(observed) == min(observed):
            continue
        predicted = [predictions[(painting, l)] for l in languages]
        contrasts.append(pearson(predicted, observed))
    if not contrasts:
        fail("no painting has {} or more languages with differing gold".format(MIN_LANGUAGES))
    contrast = sum(contrasts) / len(contrasts)

    # Log loss, per language then macro-averaged over well-covered languages.
    loss_by_language = {}
    for key, (_p, n_positive, n_annotators) in gold.items():
        loss_by_language.setdefault(key[1], []).append(
            log_loss(predictions[key], n_positive, n_annotators)
        )
    per_language = {
        language: sum(values) / len(values) for language, values in loss_by_language.items()
    }
    ranked_languages = [
        language for language, values in loss_by_language.items()
        if len(values) >= MIN_LANGUAGE_PAIRS
    ]
    if not ranked_languages:
        fail("no language has {} or more evaluation pairs".format(MIN_LANGUAGE_PAIRS))
    macro_loss = sum(per_language[l] for l in ranked_languages) / len(ranked_languages)

    scores = {
        "contrast": round(contrast, 6),
        "log_loss": round(macro_loss, 6),
        "paintings_scored": len(contrasts),
        "languages_scored": len(ranked_languages),
    }

    with open(os.path.join(output_dir, "scores.json"), "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)

    rows = "".join(
        "<tr><td>{}</td><td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
            language, value, len(loss_by_language[language]),
            "yes" if language in ranked_languages else "no",
        )
        for language, value in sorted(per_language.items(), key=lambda kv: kv[1])
    )
    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Per-language results</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; color: #333; }}
table {{ border-collapse: collapse; width: 100%; max-width: 640px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f5f5f5; }}
td:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
caption {{ text-align: left; font-weight: 600; margin-bottom: 0.75em; }}
</style></head><body>
<p>Within-painting cultural contrast: <b>{:.4f}</b> over {} paintings.</p>
<table>
<caption>Log loss per language (lower is better)</caption>
<thead><tr><th>Language</th><th>Log loss (bits)</th><th>Pairs</th><th>In average</th></tr></thead>
<tbody>{}</tbody>
</table>
</body></html>""".format(contrast, len(contrasts), rows)
    with open(
        os.path.join(output_dir, "detailed_results.html"), "w", encoding="utf-8"
    ) as handle:
        handle.write(html)

    print(
        "Scored {} (painting, language) pairs; contrast over {} paintings, log loss "
        "over {} languages with {}+ pairs".format(
            len(gold), len(contrasts), len(ranked_languages), MIN_LANGUAGE_PAIRS
        )
    )
    for name, value in scores.items():
        print("  {}: {}".format(name, value))


if __name__ == "__main__":
    main()

"""Zero-shot emotion distributions from an open (vision-)language model.

The model answers a multiple-choice question (letters A-H, one per emotion).
We never generate text: we read the next-token probabilities of the eight
letters, so there is nothing to parse and every row gets a full distribution.
With --orders 2 (default) each question is asked twice, with the options in
forward and reversed order, and the two distributions are averaged to cancel
the model's preference for particular letters.

Jobs:
  st1_text    each unique (language, caption) of the ST1 dev input, no image
  st1_image   each ST1 dev row: caption + its image (decoy rows included)
  persona     each (painting, language) with >= 5 annotators in train+val,
              plus one row per painting with no language ("none"):
              "a typical <language> speaker looks at this painting..."

Output: outputs/<job>__<model>.csv.gz with the row keys, p_<emotion> for
the eight emotions, and letter_mass (how much of the model's next-token
probability went to the eight letters at all; low values mean the prompt
is not working for that model). Interrupted runs resume where they stopped.

Usage:
  python3 vlm_probe.py --model Qwen/Qwen2.5-VL-7B-Instruct --job st1_image
  python3 vlm_probe.py --model ... --job persona --limit 40   # smoke test
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common

LETTERS = "ABCDEFGH"

ST1_TEXT_PROMPT = (
    "Someone looked at a painting and wrote the following caption in {language} "
    "about how it made them feel.\n\nCaption: {caption}\n\n"
    "Which emotion did the writer feel?\n{options}\nAnswer with the letter only.")
ST1_IMAGE_PROMPT = (
    "This is a painting. Someone looked at it and wrote the following caption in {language} "
    "about how it made them feel.\n\nCaption: {caption}\n\n"
    "Which emotion did the writer feel?\n{options}\nAnswer with the letter only.")
PERSONA_PROMPT = (
    "This is a painting. Imagine {viewer} looking at it. "
    "Which emotion is this person most likely to feel?\n{options}\nAnswer with the letter only.")


def options(order):
    return "\n".join("{}. {}".format(LETTERS[i], emotion) for i, emotion in enumerate(order))


def orders(n):
    forward = list(common.EMOTIONS)
    return [forward, forward[::-1]][:n]


def job_rows(job):
    if job == "st1_text":
        rows = pd.read_csv(common.DEV_INPUT["st1"])[["language", "caption"]].drop_duplicates()
        return rows.reset_index(drop=True), ["language", "caption"], False
    if job == "st1_image":
        return pd.read_csv(common.DEV_INPUT["st1"]), ["id"], True
    if job == "persona":
        pairs = common.painting_language_pairs(common.annotations())
        none = pairs.drop_duplicates("painting").assign(language="none")
        rows = pd.concat([pairs, none]).sort_values(["painting", "language"]).reset_index(drop=True)
        return rows, ["painting", "language"], True
    raise ValueError(job)


def prompt_text(job, row, order):
    if job == "st1_text":
        return ST1_TEXT_PROMPT.format(language=row["language"], caption=row["caption"], options=options(order))
    if job == "st1_image":
        return ST1_IMAGE_PROMPT.format(language=row["language"], caption=row["caption"], options=options(order))
    viewer = "a typical person" if row["language"] == "none" else "a typical {} speaker".format(row["language"])
    return PERSONA_PROMPT.format(viewer=viewer, options=options(order))


class Model:
    def __init__(self, name, dtype):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype] if self.cuda else torch.float32
        kwargs = dict(torch_dtype=dtype, device_map="auto") if self.cuda else dict(torch_dtype=dtype)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)
            self.processor = AutoProcessor.from_pretrained(name)
            self.tokenizer = self.processor.tokenizer
            self.vision = True
        except (ValueError, KeyError):
            self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
            self.processor = self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.vision = False
        if not self.cuda:
            self.model.to(self.device)
        self.model.eval()
        self.nan_retries = 0
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Each letter may be tokenised with or without a leading space.
        self.letter_ids = []
        for letter in LETTERS:
            ids = {self.tokenizer.encode(v, add_special_tokens=False)[0] for v in (letter, " " + letter)
                   if len(self.tokenizer.encode(v, add_special_tokens=False)) == 1}
            if not ids:
                raise RuntimeError("letter {} is not a single token for this tokenizer".format(letter))
            self.letter_ids.append(sorted(ids))

    def chat(self, text, with_image):
        if self.vision:
            content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]
            messages = [{"role": "user", "content": content}]
            return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        messages = [{"role": "user", "content": text}]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def letter_probs(self, texts, images):
        """Returns (probabilities over the 8 letters, total letter mass) per prompt.

        Some attention kernels return NaN for left-padded rows; any such row is
        recomputed on its own (no padding), so results never depend on batching.
        """
        probs, mass = self._letter_probs(texts, images)
        for i in np.where(np.isnan(probs).any(1) | np.isnan(mass))[0]:
            self.nan_retries += 1
            p, m = self._letter_probs([texts[i]], None if images is None else [images[i]])
            probs[i], mass[i] = p[0], m[0]
        return probs, mass

    @torch.no_grad()
    def _letter_probs(self, texts, images):
        prompts = [self.chat(t, images is not None) for t in texts]
        if images is not None:
            inputs = self.processor(text=prompts, images=[[im] for im in images], padding=True, return_tensors="pt")
        elif self.vision:
            inputs = self.processor(text=prompts, padding=True, return_tensors="pt")
        else:
            inputs = self.tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        try:
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
        except TypeError:
            logits = self.model(**inputs).logits[:, -1, :]
        logp = torch.log_softmax(logits.float(), dim=-1)
        letters = torch.stack([torch.logsumexp(logp[:, ids], dim=-1) for ids in self.letter_ids], dim=-1)
        mass = letters.exp().sum(-1)
        return torch.softmax(letters, dim=-1).cpu().numpy(), mass.cpu().numpy()


def load_image(name, max_side, cache):
    if name not in cache:
        image = Image.open(os.path.join(common.IMAGES, name)).convert("RGB")
        image.thumbnail((max_side, max_side))
        cache[name] = image
    return cache[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--job", required=True, choices=["st1_text", "st1_image", "persona"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--orders", type=int, default=2, choices=[1, 2])
    parser.add_argument("--max-side", type=int, default=448, help="images are shrunk to fit this box")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    parser.add_argument("--flush-every", type=int, default=50, help="batches between writes to disk")
    args = parser.parse_args()

    rows, keys, needs_image = job_rows(args.job)
    if args.limit:
        rows = rows.head(args.limit)
    os.makedirs(common.RAW, exist_ok=True)
    suffix = "__limit{}".format(args.limit) if args.limit else ""
    out = os.path.join(common.RAW, "{}__{}{}.csv.gz".format(args.job, common.slug(args.model), suffix))
    done = pd.read_csv(out) if os.path.exists(out) else None
    if done is not None:
        finished = set(map(tuple, done[keys].astype(str).to_numpy()))
        rows = rows[[tuple(k) not in finished for k in rows[keys].astype(str).to_numpy()]]
    print("{} / {}: {} rows to do{}".format(args.job, args.model, len(rows),
                                            "" if done is None else " ({} already done)".format(len(done))))
    if rows.empty:
        return

    model = Model(args.model, args.dtype)
    if needs_image and not model.vision:
        raise SystemExit("{} is a text-only model; it can only run --job st1_text".format(args.model))
    image_cache = {}
    buffer, start, batches = [], time.time(), 0
    for begin in range(0, len(rows), args.batch_size):
        batch = rows.iloc[begin:begin + args.batch_size]
        images = [load_image(n, args.max_side, image_cache) for n in batch["image"]] if needs_image else None
        total, mass = np.zeros((len(batch), 8)), np.zeros(len(batch))
        for order in orders(args.orders):
            probs, m = model.letter_probs([prompt_text(args.job, r, order) for _, r in batch.iterrows()], images)
            # probs[:, i] belongs to order[i]; put it back in the fixed emotion order.
            total += probs[:, [order.index(e) for e in common.EMOTIONS]]
            mass += m
        total, mass = total / args.orders, mass / args.orders
        frame = batch[keys].copy().reset_index(drop=True)
        for i, emotion in enumerate(common.EMOTIONS):
            frame["p_" + emotion] = np.round(total[:, i], 6)
        frame["letter_mass"] = np.round(mass, 4)
        buffer.append(frame)
        batches += 1
        if batches % args.flush_every == 0 or begin + args.batch_size >= len(rows):
            chunk = pd.concat(buffer)
            chunk.to_csv(out, mode="a", header=not os.path.exists(out), index=False, compression="gzip")
            buffer = []
            rate = (begin + len(batch)) / (time.time() - start)
            print("  {:>7d}/{} rows  {:.1f} rows/s  eta {:.0f} min".format(
                begin + len(batch), len(rows), rate, (len(rows) - begin - len(batch)) / rate / 60), flush=True)

    info = {"model": args.model, "job": args.job, "orders": args.orders, "max_side": args.max_side,
            "dtype": args.dtype, "rows": int(len(rows)), "nan_retries": model.nan_retries, "seconds": round(time.time() - start),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    with open(out.replace(".csv.gz", ".json"), "w") as handle:
        json.dump(info, handle, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

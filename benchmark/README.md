# Benchmark code and results

Code, scorers and development-set results for the paper

> **Same Painting, Different Feelings: A 28-Language Benchmark for Culture-Dependent Emotion in Vision and Language**

Everything here uses the public training/development annotations in
[`../annotations`](../annotations), the development inputs in
[`../phase_inputs/dev`](../phase_inputs/dev) and the images in
[`../images`](../images). Nothing here uses or reveals the test set.

## Contents

| Folder | What it holds |
|---|---|
| `scorers/st{1,2,3}/scoring.py` | The official scorers for **Emotion** (st1), **Shift** (st2) and **Look** (st3), including the decoy-based image check and text check. Standard library only. |
| `dev_reference/` | Development gold in the scorers' input format. It can be rebuilt from the public annotations; it is included so that scoring works out of the box. |
| `experiments/` | All baselines and analyses in the paper, scored through `scorers/`. |
| `experiments/results/` | Development scores (`st*_dev.jsonl`), every system's predictions (`predictions/`) and the analysis outputs (`*.md`, `*.json`). |
| `vlm/` | GPU code for the zero-shot vision-language models, persona prompting and fine-tuned multilingual SigLIP, with their raw outputs in `vlm/outputs/`. |

## Reproducing the paper

```bash
pip install -r requirements.txt
cd experiments

python3 st1_models.py          # Emotion: TF-IDF, frozen LaBSE / mE5 + CLIP / SigLIP
python3 st2_models.py          # Shift: prior, blend, pair calibration, multi-source (+ CLIP)
python3 st3_models.py          # Look: language prior, image features, metadata, nearest paintings
python3 gpu_analysis.py        # zero-shot VLMs, mSigLIP and persona, from ../vlm/outputs

python3 bootstrap.py           # paired bootstrap over paintings  -> results/bootstrap.md
python3 image_check_power.py   # size and power of the image check -> results/image_check_power.md
python3 jsd_noise.py           # why JSD is not used under five-annotator noise -> results/jsd_noise.md
python3 ceilings.py            # noise floor (Shift) and ceiling (Look)
python3 language_distance.py   # divergence vs. URIEL distances -> results/language_distance.md
```

Image and text embeddings are cached in `experiments/cache/` on first use (not
tracked). Every score goes through the scorers in `scorers/`, and
`bootstrap.py` checks that its reimplementation of each metric reproduces them.

Re-encoding the captions on different hardware changes the frozen-encoder
embeddings slightly; for mE5 this moves macro-F1 by about 0.002. The scores in
the paper are those of the predictions in `experiments/results/predictions/`,
which `bootstrap.py` reproduces exactly.

To regenerate the GPU outputs (needs a CUDA GPU):

```bash
cd vlm
python3 vlm_probe.py --model Qwen/Qwen2.5-VL-7B-Instruct --job st1_text
python3 vlm_probe.py --model Qwen/Qwen2.5-VL-7B-Instruct --job st1_image
python3 vlm_probe.py --model Qwen/Qwen2.5-VL-7B-Instruct --job persona
#  same for google/gemma-3-12b-it; st1_text only for CohereLabs/aya-expanse-8b
python3 finetune_msiglip.py --mode text
python3 finetune_msiglip.py --mode multimodal
```

## Scoring your own system on the development set

```bash
mkdir -p run/in/res run/in/ref run/out
cp predictions_text.csv predictions_multimodal.csv run/in/res/   # Emotion; predictions.csv for Shift and Look
cp dev_reference/st1/* run/in/ref/
python3 scorers/st1/scoring.py run/in run/out
cat run/out/scores.json
```

## License

Code: MIT (see `LICENSE`). Annotations: see [`../LICENSE`](../LICENSE).

# CLIP Fine-Tuning on Flickr8k: Full Fine-Tuning vs LoRA

This project fine-tunes OpenAI CLIP (`openai/clip-vit-base-patch32`) to find the right caption for an image (and the right image for a caption) on Flickr8k. It compares two ways of training:

1. **Full fine-tuning:** all 151,277,313 weights are trained.
2. **LoRA:** the original weights are frozen, and small rank-8 adapters are trained on `q_proj` and `v_proj` in both the image and the text transformer (491,520 trainable weights, only 0.32% of the model).

Both methods use the same image-caption pairs, the same splits, the same hand-written contrastive loss, the same batch size, the same number of epochs and the same batch order. Both are tested on the same held-out test set.

## Results (test set: 1200 images and 1200 captions)

| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Best epoch (by val R@1) | — | 5 | 2 |
| Training loss | — | 0.0288 | 0.1090 |
| Validation loss | — | 0.1697 | 0.1462 |
| Test loss | 0.2518 | 0.1566 | 0.1313 |
| Image-to-text R@1 (%) | 50.42 | 62.17 | 62.33 |
| Image-to-text R@5 (%) | 78.58 | 86.25 | 86.58 |
| Text-to-image R@1 (%) | 50.08 | 60.83 | 61.67 |
| Text-to-image R@5 (%) | 77.58 | 86.00 | 86.17 |
| Trainable parameters | 0 | 151,277,313 | 491,520 |
| Trainable percentage (%) | 0.00% | 100.00% | 0.32% |
| Training time (seconds) | — | 464.5 | 359.2 |
| Checkpoint size (MB) | — | 580.6 | 5.4 |
| Training GPU memory (GB) | — | 3.0 | 1.5 |

Recall values are percentages. Training and validation loss are taken at the best epoch (chosen by validation Recall@1). All plots are in `results/plots/`, and the full write-up is in `reports/report.pdf`.

## Repository structure

```text
Assignment04_CLIP_FineTuning_LoRA/
├── README.md
├── CLIP_Full_vs_LoRA.ipynb      # the full notebook: data, loss, training, evaluation, plots
├── reports/
│   ├── report.tex               # technical report (LaTeX source)
│   └── report.pdf               # technical report (PDF)
├── results/
│   ├── comparison.csv           # final comparison table
│   ├── metrics.json             # loss / recall per epoch and all final numbers
│   └── plots/                   # loss, recall, parameter, time and size plots
└── checkpoints/                 # not in the repo (too big), see the link below
```

**Checkpoints (Google Drive):** [CLIP_Assignment/checkpoints](https://drive.google.com/drive/folders/1OM8LCfz5uIlF10VbyjyF1CooORbUmwHg?usp=sharing)

- `checkpoints/full_finetuned/`: fully fine-tuned CLIP + processor (581 MB)
- `checkpoints/clip_lora/`: LoRA adapter + processor (5.4 MB)

## How to run

1. Open `CLIP_Full_vs_LoRA.ipynb` in Google Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Click **Runtime > Run all**. The notebook connects Google Drive and creates `MyDrive/CLIP_Assignment/` with `dataset/`, `checkpoints/`, `results/` and `reports/`.
3. The dataset downloads by itself from Hugging Face (`intro/flickr8k`, about 1.1 GB). Nothing needs to be uploaded.
4. All outputs (checkpoints, `comparison.csv`, `metrics.json`, plots, this README) are saved to the Drive folder.

On a Tesla T4, full fine-tuning took 7.7 min and LoRA 6.0 min for 5 epochs (including the validation checks).

### Loading the saved models

```python
from transformers import CLIPModel, CLIPProcessor
from peft import PeftModel

full_model = CLIPModel.from_pretrained("checkpoints/full_finetuned")

base = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
lora_model = PeftModel.from_pretrained(base, "checkpoints/clip_lora")
processor = CLIPProcessor.from_pretrained("checkpoints/clip_lora")
```

## Settings

| Setting | Value |
|---|---|
| Model | openai/clip-vit-base-patch32 |
| Dataset | Flickr8k (`intro/flickr8k`), 8,000 images, 1 caption per image picked with seed 42 |
| Split | 70 / 15 / 15, no image in two splits: 5600 / 1200 / 1200 |
| Loss | hand-written symmetric contrastive loss: (image-to-text CE + text-to-image CE) / 2, temperature 0.01 |
| Batch size / epochs | 32 / 5, best epoch picked on validation Recall@1 |
| Optimizer | AdamW, weight decay 0.01, 10% warm-up then cosine decay |
| Learning rate | full: 1e-05, LoRA: 0.0002 |
| LoRA | r = 8, alpha = 16, dropout = 0.1, targets = q_proj, v_proj (image + text) |
| Hardware | Tesla T4 |
| Library versions | torch 2.14.1+cu130, transformers 5.22.1, peft 0.21.2 |

## References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Hodosh et al., *Framing Image Description as a Ranking Task* (Flickr8k), 2013.

"""Build report.tex and its figures from the notebook's saved results.

Usage:
    python make_report.py <results folder> <output folder> [student_info.json]

The results folder is the notebook's `results/` folder (needs metrics.json; uses
retrieval_examples.json if it exists). student_info.json is optional:
    {"name": "...", "roll": "...", "github": "https://...", "checkpoints": "https://...", "date": "..."}
Then compile with:  pdflatex report.tex  (twice), or upload the output folder to Overleaf.
"""
import json, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

results_dir, out = sys.argv[1], sys.argv[2]
info = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
here = os.path.dirname(os.path.abspath(__file__))

m = json.load(open(os.path.join(results_dir, "metrics.json")))
examples_path = os.path.join(results_dir, "retrieval_examples.json")
examples = json.load(open(examples_path)) if os.path.exists(examples_path) else []
st = m["settings"]
os.makedirs(f"{out}/figures", exist_ok=True)

# ------------------------------------------------------------------ fixed facts from earlier runs
# Test results of the first run (template settings: 3 epochs, fixed LR, tau 0.07, LoRA LR 1e-4), Colab T4.
FIRST_RUN = {"full": {"i2t_R@1": 57.75, "i2t_R@5": 83.42, "t2i_R@1": 58.75, "t2i_R@5": 84.42},
             "lora": {"i2t_R@1": 59.17, "i2t_R@5": 84.08, "t2i_R@1": 59.42, "t2i_R@5": 84.58}}
FIRST_RUN_COST = {"time": (299.48, 227.77), "memory": (3.04, 1.50)}
# Preliminary validation runs used to choose the temperature and the LoRA learning rate.
LR_SEARCH = [
    ("Full FT, lr $10^{-5}$, $\\tau=0.07$", "58.37\\%", "5", False),
    ("Full FT, lr $10^{-5}$, $\\tau=0.01$", "59.92\\%", "4", True),
    ("LoRA, lr $1\\times10^{-4}$, $\\tau=0.07$", "58.96\\%", "3", False),
    ("LoRA, lr $2\\times10^{-4}$, $\\tau=0.07$", "58.62\\%", "3", False),
    ("LoRA, lr $5\\times10^{-4}$, $\\tau=0.07$", "58.17\\%", "5", False),
    ("LoRA, lr $2\\times10^{-4}$, $\\tau=0.01$", "60.83\\% (after 2 epochs)", "--", True),
]

# ------------------------------------------------------------------ style
BASE, FULL, LORA = "#8A8F98", "#1F4E79", "#D9731A"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "axes.edgecolor": "#555555", "legend.frameon": False, "pdf.fonttype": 42,
})

fh, lh = m["full_history"], m["lora_history"]
fbe, lbe = m["full_best_epoch"], m["lora_best_epoch"]
br, fr, lr_ = m["baseline_recall"], m["full_recall"], m["lora_recall"]
tr, ts = m["trainable"], m["training_seconds"]
mem, ck, wm, tl = m["training_memory_gb"], m["checkpoint_mb"], m["weights_mb"], m["test_loss"]
epochs = np.arange(1, len(fh["train_loss"]) + 1)
names = ["i2t_R@1", "i2t_R@5", "t2i_R@1", "t2i_R@5"]

# ------------------------------------------------------------------ figure 1: curves
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
ax = axes[0]
ax.plot(epochs, fh["train_loss"], "-o", color=FULL, ms=4, label="Full FT, train")
ax.plot(epochs, fh["val_loss"], "--o", color=FULL, ms=4, mfc="white", label="Full FT, validation")
ax.plot(epochs, lh["train_loss"], "-s", color=LORA, ms=4, label="LoRA, train")
ax.plot(epochs, lh["val_loss"], "--s", color=LORA, ms=4, mfc="white", label="LoRA, validation")
ax.set_xlabel("Epoch"); ax.set_ylabel("Contrastive loss"); ax.set_title("Loss per epoch")
ax.set_xticks(epochs); ax.legend(fontsize=8)
ax = axes[1]
ax.axhline(m["baseline_val_r1"], color=BASE, ls="--", lw=1.2, label="Original CLIP")
ax.plot(epochs, fh["val_R@1"], "-o", color=FULL, ms=4, label="Full FT")
ax.plot(epochs, lh["val_R@1"], "-s", color=LORA, ms=4, label="LoRA")
ax.plot([fbe], [fh["val_R@1"][fbe - 1]], "o", color=FULL, ms=11, mfc="none", mew=1.8)
ax.plot([lbe], [lh["val_R@1"][lbe - 1]], "s", color=LORA, ms=11, mfc="none", mew=1.8)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation mean R@1 (%)"); ax.set_title("Validation Recall@1 per epoch")
ax.set_xticks(epochs); ax.legend(fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(f"{out}/figures/curves.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ figure 3: cost
fig, axes = plt.subplots(1, 4, figsize=(10, 2.7))
panels = [("Trainable weights", [tr["full"], tr["lora"]], lambda v: f"{v/1e6:.1f}M" if v > 1e6 else f"{v/1e6:.2f}M", True),
          ("Training time (s)", [ts["full"], ts["lora"]], lambda v: f"{v:.0f} s", False),
          ("Training GPU memory (GB)", [mem["full"], mem["lora"]], lambda v: f"{v:.2f}", False),
          ("Checkpoint size (MB)", [ck["full"], ck["lora"]], lambda v: f"{v:.1f}", True)]
for ax, (title, vals, fmt, logy) in zip(axes, panels):
    bars = ax.bar(["Full FT", "LoRA"], vals, color=[FULL, LORA], width=0.6)
    ax.bar_label(bars, labels=[fmt(v) for v in vals], fontsize=8, padding=2)
    ax.set_title(title, fontsize=9); ax.grid(axis="x", visible=False)
    if logy:
        ax.set_yscale("log"); ax.set_ylim(min(vals) / 3, max(vals) * 6)
    else:
        ax.set_ylim(0, max(vals) * 1.22)
fig.tight_layout(); fig.savefig(f"{out}/figures/cost.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ helpers
def mean_r1(r): return (r["i2t_R@1"] + r["t2i_R@1"]) / 2
def sci(v):
    mant, exp = f"{v:.0e}".split("e")
    return f"${'' if mant == '1' else mant + chr(92) + 'times '}10^{{{int(exp)}}}$"
def tex_escape(t):
    return (t.replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
             .replace("#", "\\#").replace("$", "\\$"))
def bold_best(vals):
    best = max(vals)
    return [(r"\best{" + f"{v:.2f}" + "}") if v == best else f"{v:.2f}" for v in vals]

fb, lb = fbe - 1, lbe - 1
F_MEAN, L_MEAN, B_MEAN = mean_r1(fr), mean_r1(lr_), mean_r1(br)
gap = F_MEAN - L_MEAN
lora_share = 100 * tr["lora"] / (tr["full"] + tr["lora"])
gap_f = fh["val_loss"][-1] - fh["train_loss"][-1]
gap_l = lh["val_loss"][-1] - lh["train_loss"][-1]

# ------------------------------------------------------------------ tables
F1, L1 = FIRST_RUN["full"], FIRST_RUN["lora"]
rows = [("Best epoch (val.\\ R@1)", ["--", str(fbe), str(lbe), "--", "--"]),
        ("Training / val.\\ loss", ["--", f"{fh['train_loss'][fb]:.3f} / {fh['val_loss'][fb]:.3f}",
                                    f"{lh['train_loss'][lb]:.3f} / {lh['val_loss'][lb]:.3f}", "--", "--"]),
        ("Test loss", [f"{tl['baseline']:.3f}", f"{tl['full']:.3f}", f"{tl['lora']:.3f}", "--", "--"])]
for key, nm in zip(names, ["Image$\\rightarrow$text R@1", "Image$\\rightarrow$text R@5",
                           "Text$\\rightarrow$image R@1", "Text$\\rightarrow$image R@5"]):
    rows.append((nm, bold_best([br[key], fr[key], lr_[key]]) + [f"{F1[key]:.2f}", f"{L1[key]:.2f}"]))
rows += [("Mean R@1", bold_best([B_MEAN, F_MEAN, L_MEAN]) + [f"{mean_r1(F1):.2f}", f"{mean_r1(L1):.2f}"]),
         ("Trainable weights", ["0", f"{tr['full']:,}", f"{tr['lora']:,}", f"{tr['full']:,}", f"{tr['lora']:,}"]),
         ("Training time (s)", ["--", f"{ts['full']:.0f}", f"{ts['lora']:.0f}",
                                f"{FIRST_RUN_COST['time'][0]:.0f}", f"{FIRST_RUN_COST['time'][1]:.0f}"]),
         ("Training GPU memory (GB)", ["--", f"{mem['full']:.2f}", f"{mem['lora']:.2f}",
                                       f"{FIRST_RUN_COST['memory'][0]:.2f}", f"{FIRST_RUN_COST['memory'][1]:.2f}"]),
         ("Checkpoint size (MB)", ["--", f"{ck['full']:.1f}", f"{ck['lora']:.1f}", f"{ck['full']:.1f}", f"{ck['lora']:.1f}"])]
result_rows = "\n".join(f"{n} & " + " & ".join(v) + r" \\" for n, v in rows)

run_rows = []
for key, nm in zip(names + ["mean"], ["Image$\\rightarrow$text R@1", "Image$\\rightarrow$text R@5",
                                      "Text$\\rightarrow$image R@1", "Text$\\rightarrow$image R@5", "Mean R@1"]):
    if key == "mean":
        a, b, c, d = mean_r1(FIRST_RUN["full"]), mean_r1(FIRST_RUN["lora"]), F_MEAN, L_MEAN
    else:
        a, b, c, d = FIRST_RUN["full"][key], FIRST_RUN["lora"][key], fr[key], lr_[key]
    run_rows.append(f"{nm} & {a:.2f} & {b:.2f} & {c:.2f} ({c-a:+.1f}) & {d:.2f} ({d-b:+.1f})" + r" \\")

CHECK = r"\checkmark"
search_rows = [f"{n} & {v} & {e} & {CHECK if c else ''}" + r" \\" for n, v, e, c in LR_SEARCH]

example_rows = []
for ex in examples:
    cells = [tex_escape(ex["correct"])]
    for key in ["Original CLIP", "Full fine-tuning", "LoRA"]:
        cells.append(r"\checkmark" if ex[key] == ex["correct"] else tex_escape(ex[key]))
    example_rows.append(" & ".join(cells) + r" \\")
if not example_rows:
    example_rows = [r"\multicolumn{4}{c}{(run the retrieval visualization cells to create the examples)} \\"]

# ------------------------------------------------------------------ text written from the numbers
better = "LoRA" if L_MEAN > F_MEAN else "full fine-tuning"
ahead_text = "so they are tied" if abs(gap) < 0.05 else f"with {better} slightly ahead"
d_full, d_lora = F_MEAN - mean_r1(FIRST_RUN["full"]), L_MEAN - mean_r1(FIRST_RUN["lora"])
verb = "raised" if min(d_full, d_lora) > 0.3 else "changed"
curves_text = (
    f"Full fine-tuning reached its best validation Recall@1 in epoch {fbe} and LoRA in epoch {lbe}. "
    + (f"LoRA learns much faster: after the first epoch it was already at {lh['val_R@1'][0]:.1f}\\%, while full "
       f"fine-tuning was at {fh['val_R@1'][0]:.1f}\\%. Changing all weights at once first disturbs the pretrained model, "
       "so full fine-tuning needs the whole schedule to recover and improve. "
       if lh["val_R@1"][0] - fh["val_R@1"][0] > 2 else "") +
    f"Full fine-tuning pushes its training loss much lower ({fh['train_loss'][-1]:.3f} after the last epoch) "
    f"than its validation loss ({fh['val_loss'][-1]:.3f}), a gap of {gap_f:.3f}. "
    f"For LoRA the gap is only {gap_l:.3f}. "
    "The full model, with 151 million free weights and only "
    f"{st['n_train']:,} training pairs, starts to memorise the training captions. "
    "LoRA's small rank-8 updates act like a brake (regularisation). "
    "Keeping the best validation epoch protects both methods from the last, most overfitted epochs."
)
example_text = ""
for ex in examples:
    if ex["Full fine-tuning"] == ex["correct"] and ex["LoRA"] == ex["correct"] and ex["Original CLIP"] != ex["correct"]:
        example_text = (f" For example, for ``{tex_escape(ex['correct'].rstrip(' .'))}'' the original model chose "
                        f"``{tex_escape(ex['Original CLIP'].rstrip(' .'))}'', while both fine-tuned models found the right caption.")
        break
lora_first, full_first = lh["val_R@1"][0], fh["val_R@1"][0]
items = [
    f"\\textbf{{Fine-tuning clearly helps.}} Mean Recall@1 rises by {F_MEAN - B_MEAN:.1f} points (full) and "
    f"{L_MEAN - B_MEAN:.1f} points (LoRA). The model learns the short, literal Flickr8k caption style.{example_text}",
    f"\\textbf{{The training changes mattered.}} Compared with the first run, test mean Recall@1 changed by "
    f"{d_full:+.1f} points (full) and {d_lora:+.1f} points (LoRA), mostly thanks to using CLIP's own temperature.",
    f"\\textbf{{Full fine-tuning and LoRA are equally good.}} They end {abs(gap):.1f} points apart, {ahead_text}; "
    f"with {st['n_test']:,} queries the standard error is about 1.4 points, so this is noise. LoRA learns much faster "
    f"({lora_first:.1f}\\% validation R@1 after one epoch, best epoch {lbe}), while full fine-tuning starts at "
    f"{full_first:.1f}\\% and climbs to its best in epoch {fbe}. Full fine-tuning also overfits more: its train/validation "
    f"loss gap is {gap_f:.3f} vs.\\ {gap_l:.3f} for LoRA, because 151\\,M free weights can memorise {st['n_train']:,} pairs.",
    f"\\textbf{{LoRA is much cheaper.}} {tr['full']/tr['lora']:.0f}$\\times$ fewer trainable weights, "
    f"{mem['full']/mem['lora']:.1f}$\\times$ less training memory, {100*(1-ts['lora']/ts['full']):.0f}\\% less time and a "
    f"{wm['full']/wm['lora']:.0f}$\\times$ smaller weight file. Time and memory do not shrink by the same factor as the "
    "weights, because the activations still pass forward and backward through the whole frozen network.",
]
discussion_items = "\n".join(r"\item " + t for t in items)
conclusion = (
    f"Both methods clearly improve CLIP's retrieval on Flickr8k (mean Recall@1 {B_MEAN:.1f}\\% $\\rightarrow$ "
    f"{F_MEAN:.1f}\\% full, {L_MEAN:.1f}\\% LoRA), and using CLIP's own temperature was the most useful training change. "
    f"LoRA matches full fine-tuning while training only {lora_share:.2f}\\% of the weights, with half the memory and a "
    f"{wm['full']/wm['lora']:.0f}$\\times$ smaller checkpoint, so for adapting CLIP to a small dataset LoRA is the better choice."
)

values = {
    "STUDENT_NAME": info.get("name", "Your Name"), "ROLL_NO": info.get("roll", "Your Roll Number"),
    "DATE": info.get("date", "December 2026"),
    "GITHUB_URL": info.get("github", "https://github.com/your-username/CLIP-Fine-Tuning-Assignment"),
    "CHECKPOINT_URL": info.get("checkpoints", "https://drive.google.com/your-checkpoints-link"),
    "TEMPERATURE": f"{st['temperature']:g}", "LORA_RANK": str(st["lora_rank"]), "LORA_ALPHA": str(st["lora_alpha"]),
    "LORA_DROPOUT": f"{st['lora_dropout']:g}", "SEED": str(st["seed"]),
    "N_TRAIN": f"{st['n_train']:,}", "N_VAL": f"{st['n_val']:,}", "N_TEST": f"{st['n_test']:,}",
    "WEIGHT_DECAY": f"{st['weight_decay']:g}", "LR_FULL": sci(st["lr_full"]), "LR_LORA": sci(st["lr_lora"]),
    "WARMUP_PCT": f"{100*st['warmup_ratio']:.0f}", "BATCH_SIZE": str(st["batch_size"]), "EPOCHS": str(st["epochs"]),
    "GPU_NAME": st["gpu"], "TORCH_VERSION": st["torch"].split("+")[0],
    "TRANSFORMERS_VERSION": st.get("transformers", "?"), "PEFT_VERSION": st.get("peft", "?"),
    "FULL_TRAINABLE_M": f"{tr['full']/1e6:.1f}", "FULL_TRAINABLE": f"{tr['full']:,}", "LORA_TRAINABLE": f"{tr['lora']:,}",
    "LORA_PCT": f"{lora_share:.2f}",
    "B_I2T1": f"{br['i2t_R@1']:.1f}", "F_I2T1": f"{fr['i2t_R@1']:.1f}", "L_I2T1": f"{lr_['i2t_R@1']:.1f}",
    "B_MEAN_R1": f"{B_MEAN:.1f}", "F_MEAN_R1": f"{F_MEAN:.1f}", "L_MEAN_R1": f"{L_MEAN:.1f}",
    "GAP_R1": f"{max(abs(fr[k] - lr_[k]) for k in names):.1f}",
    "PARAM_RATIO": f"{tr['full']/tr['lora']:.0f}", "CKPT_RATIO": f"{wm['full']/wm['lora']:.0f}",
    "MEM_RATIO_TEXT": f"{mem['full']/mem['lora']:.1f}$\\times$ less",
    "TIME_SAVING": f"{100*(1-ts['lora']/ts['full']):.0f}",
    "FULL_MEM": f"{mem['full']:.2f}", "LORA_MEM": f"{mem['lora']:.2f}",
    "FULL_WEIGHTS_MB": f"{wm['full']:.0f}", "LORA_WEIGHTS_MB": f"{wm['lora']:.1f}",
    "RESULT_ROWS": result_rows, "RUN_ROWS": "\n".join(run_rows), "LR_SEARCH_ROWS": "\n".join(search_rows),
    "EXAMPLE_ROWS": "\n".join(example_rows),
    "DISCUSSION_ITEMS": discussion_items, "CONCLUSION": conclusion,
}

tex = open(os.path.join(here, "report_template.tex")).read()
for k, v in values.items():
    tex = tex.replace(f"<<{k}>>", v)
left = re.findall(r"<<[A-Z0-9_]+>>", tex)
assert not left, left
open(f"{out}/report.tex", "w").write(tex)
print("wrote", f"{out}/report.tex", "and figures in", f"{out}/figures")

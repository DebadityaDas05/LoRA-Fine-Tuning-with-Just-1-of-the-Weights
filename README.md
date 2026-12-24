# 3.8 — LoRA: Fine-Tuning with Just 1% of the Weights

**Topic:** Fine-Tuning Concepts Part 2  
**Author:** Debaditya Das  
**Base Model:** `distilbert-base-uncased`  
**Dataset:** `rotten_tomatoes` (`cornell-movie-review-data/rotten_tomatoes`) — **1,000 train rows / 300 test rows**  
**LoRA Settings:** `r=8`, `lora_alpha=16`, `target_modules=['q_lin', 'v_lin']`  
**Setup:** Runs on a free **Google Colab T4 GPU** (and verified locally on an `NVIDIA GeForce RTX 5050 Laptop GPU`)  
**Video Demo:** [Watch on Google Drive](https://drive.google.com/file/d/12Y1Wr_Bl-eCBXAumGtirPX9YNhQKRVpc/view?usp=sharing)

---

## 💡 The Core Idea: Sticky Notes vs. Rewriting the Book

Full fine-tuning updates **every single weight** in a pretrained model and forces you to store a full copy of the model for every downstream task (~255 MB for DistilBERT, ~14 GB for a 7B LLM).

**LoRA (Low-Rank Adaptation)** freezes the base model and injects tiny trainable low-rank matrices (`A` and `B`) into selected attention layers — like **adding small sticky notes to a textbook instead of rewriting the entire book**.

> **QLoRA in one line:** *QLoRA loads the frozen base model in 4-bit quantized precision and trains LoRA adapters on top — letting you fine-tune massive LLMs on a single free or consumer GPU.*

---

## 📊 Measured Results (1 Epoch, `seed=42`)

All metrics below are reproduced by [`lora_finetune.py`](lora_finetune.py) and saved in [`outputs/results.json`](outputs/results.json).

| Metric | Full Fine-Tuning | LoRA (`r=8, α=16`) | Comparison |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | 66,955,010 (100.00%) | **739,586 (1.09%)**\* | ~92× fewer updated |
| **Saved Disk Size** | 255.43 MB | **2.83 MB** | **90.2× smaller (-98.89%)** |
| **Peak GPU Memory** | 1,142.96 MB | **566.50 MB** | **50.4% less VRAM** |
| **Training Time (1 epoch)** | 7.18 s | 23.78 s\*\* | Warmup dominates at 67M |
| **Test Accuracy (300 rows)** | 68.67% | **79.33%** | **+10.66 pts** |

\* Breakdown of LoRA trainable parameters: **`147,456` (0.22%)** in LoRA adapter matrices (`q_lin`, `v_lin`) + **`592,130` (0.87%)** in the newly initialized DistilBERT sequence classification head (`modules_to_save`).  
\*\* On a small 67M-parameter DistilBERT, first-run CUDA kernel initialization adds ~17s to whichever run executes first (LoRA ran first). At 7B–70B LLM scale, LoRA cuts memory, step time, and storage dramatically.

### Required Example Sentence Predictions (LoRA Adapter)

| Input Sentence | Predicted Sentiment | Confidence |
| :--- | :---: | :---: |
| `'A heartwarming film with brilliant acting'` | **Positive** | **98.19%** |
| `'A dull and lifeless mess'` | **Negative** | **93.33%** |

### Saved LoRA Adapter Contents (`outputs/lora_adapter/`)

| File | Size |
| :--- | :---: |
| `adapter_model.safetensors` | 2,892.77 KB (~2.82 MB) |
| `README.md` | 5.05 KB |
| `adapter_config.json` | 1.19 KB |
| **Total Folder** | **2.83 MB** (vs **255.43 MB** full model) |

![Full Fine-Tuning vs LoRA Comparison Chart](outputs/comparison_chart.png)

---

## 📁 Project Structure

```text
.
├── lora_distilbert_rotten_tomatoes.ipynb   # Colab-ready Jupyter Notebook (with outputs)
├── lora_finetune.py                        # Standalone script (LoRA + Full FT comparison)
├── build_slides.py                         # Generates the PowerPoint comparison deck
├── slides/
│   └── LoRA_vs_Full_FineTuning.pptx        # 3-slide deck (analogy, comparison+QLoRA, results)
├── outputs/
│   ├── lora_adapter/                       # Saved PEFT adapter (2.83 MB)
│   ├── full_model/                         # Saved full model (~255 MB, gitignored)
│   ├── comparison_chart.png                # 4-panel comparison visual
│   └── results.json                        # Exact measured metrics & predictions
├── VIDEO_SCRIPT.md                         # Walkthrough cue card matching Suggested Video Flow
├── requirements.txt
└── .gitignore
```

---

## 🚀 How to Run

### Option A — Google Colab (Free T4 GPU)
1. Upload `lora_distilbert_rotten_tomatoes.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. The first cell automatically installs `peft`, `datasets`, and `accelerate` if missing.

### Option B — Local GPU / Python (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install CUDA 12.8 PyTorch (or use uv pip install for faster downloads)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python lora_finetune.py
python build_slides.py
```
In VS Code, select the **`.venv`** interpreter as your Jupyter kernel when opening `lora_distilbert_rotten_tomatoes.ipynb`.

---

## 📝 Submission Checklist

- [x] Loads `distilbert-base-uncased` and wraps with `get_peft_model(model, LoraConfig(...))`
- [x] Uses `r=8`, `lora_alpha=16`, `target_modules=['q_lin', 'v_lin']`
- [x] Uses `rotten_tomatoes` (1,000 shuffled train rows, 300 shuffled test rows)
- [x] Calls `print_trainable_parameters()` and shows ~1% trainable (`1.09%` total / `0.22%` LoRA-only)
- [x] Trains for 1 epoch and prints test accuracy (`79.33%`)
- [x] Tests `'A heartwarming film with brilliant acting'` and `'A dull and lifeless mess'`
- [x] Saves the adapter (`2.83 MB`) and compares against the full model (`255.43 MB` — **90.2× smaller**)
- [x] Presentation slide: Full Fine-Tuning vs LoRA (**memory, time, storage**) + **QLoRA one-liner**
- [x] **Video Link:** [https://drive.google.com/file/d/12Y1Wr_Bl-eCBXAumGtirPX9YNhQKRVpc/view?usp=sharing](https://drive.google.com/file/d/12Y1Wr_Bl-eCBXAumGtirPX9YNhQKRVpc/view?usp=sharing)
- [ ] **Project Link (GitHub / Notebook):** `<add link after pushing>`

> **Dataset ID note:** Newer versions of `huggingface_hub` (≥2.x) + `datasets` (≥5.x) require a `namespace/name` repo ID, so this project uses the official canonical repo ID `"cornell-movie-review-data/rotten_tomatoes"`.

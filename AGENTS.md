# AGENTS.md — Wearable SLIP Distillation & Edge Intelligence

## 1. Environment & Hardware Guardrails
- **Shell:** Windows PowerShell / CMD (avoid Unix-only `/tmp` or `sed` commands).
- **Hardware:** Ryzen 5 5600H | GTX 1650 (4 GB VRAM) | 16 GB RAM (~6 GB free).
- **SLIP Teacher Execution:** Load `leochen085/SLIP` (`trust_remote_code=True`) in `eval()` + `torch.no_grad()` + `torch.float16` on `cuda` (~804 MB VRAM). Use `model.get_sensor_embedding(...)` directly; never run Gemma-3 text decoding.
- **Local Datasets In-Place:** Never copy, upload, or duplicate datasets (`UCI HAR`, `PAMAP2`, `WESAD`, `PPG-DaLiA` `.zip`, `BIDSleep` 27 GB). Stream BIDSleep from disk; read `PPG-DaLiA` directly from `.zip`.

## 2. Repo Map & Commands
- **Stack:** Python, PyTorch, Hugging Face `transformers`
- **Verify / Test:** `python -m pytest -q` (update with exact repo commands during Stage 1)
- **Key Paths (Populate exact paths in Stage 1):**
  - `src/datasets/` — Dataset adapters, participant splits, quality masks
  - `src/models/` — Lightweight wearable student + multitask heads (Activity, Sleep, HR)
  - `src/distill/` — SLIP teacher wrapper, feature cache, distillation losses
  - `checkpoints/` — Local `leochen085/SLIP` weights (gitignored)
  - `cache/slip_emb/` — Resumable memmap/`.pt` teacher embeddings + metadata (gitignored)

## 3. Codex Token-Saving Rules (Strict)
- **Zero blind exploration:** Check Section 2 first. Never run recursive `Get-ChildItem -Recurse` or broad `rg` across `data/`, `checkpoints/`, `cache/`, or `.git/`.
- **Silence progress bars:** Always set `$env:TQDM_DISABLE="1"` and `$env:HF_HUB_DISABLE_PROGRESS_BARS="1"` before running Python scripts so progress bars don't flood terminal output tokens.
- **Cap shell output at 40 lines:** Pipe verbose commands to a log and read only the tail:
  `python script.py *> run.log; Get-Content run.log -Tail 30`
- **Targeted file reads:** Read specific line ranges (`Get-Content path | Select-Object -Index 0..119`) instead of dumping full >300-line files.
- **Terse responses:** Output code changes, exact metrics, and direct answers only. Zero preambles or recaps.
- **Reset context between stages:** After updating Section 5 at the end of Stage 1–2, start a fresh Codex session (`/new`) for Stage 3–4 so stale tool outputs don't accumulate.

## 4. Known Pitfalls & Decisions (Max 6 Bullets)
- **Teacher scope:** SLIP remains the project teacher; the official frozen NormWear v1.0.0 checkpoint is allowed only for the bounded 2026-12-10 comparison. No NormWear2, LIMU-BERT, or SLIP-Llama work.
- **Patch alignment:** Keep `FlexMLP` `patch_size` identical across all cached splits.
- **Modality check required:** Verify real channel names, sampling rates, units, masks and pretrained distribution per dataset before feature extraction; never substitute unsupported channels.
- **No fabricated logits:** SLIP outputs 640-d embeddings, not task logits—use projection-head Cosine + Relational KD alongside masked supervised task losses.
- **Strict split isolation:** Never fit normalization stats or teacher caches using validation/test participant IDs.
- **Baseline freeze:** Never overwrite existing supervised-only student metrics or MCU export artifacts until the distilled student is evaluated.

## 5. Active State (Agent Updates This Block Only — Keep < 10 Lines)
- **Stage:** Custom teachers → FP32 Student 1 phase complete; four specialist teachers and matched A/B runs finished from random initialization.
- **Data/splits:** Existing participant manifests/caches preserved; only approved BIDSleep 6/2/2 subset used; test labels accessed after validation selection.
- **Selection:** Student A supervised selected by validation (0.5128) over B custom-distilled (0.5082), epoch 14; selected FP32 checkpoint has 59,953 parameters.
- **Test:** A UCI/PAMAP2/sleep/WESAD macro-F1 .689/.247/.200/.402; HR MAE/RMSE 12.13/16.42 bpm. B scores and all class metrics are in the report JSON.
- **Finding:** Distillation did not win validation selection; test B improves UCI/PAMAP2/WESAD but regresses sleep and HR versus A. Shared-model negative transfer remains, especially HR/PAMAP2.
- **Artifacts:** `phase-a/artifacts/custom_teachers_student1_fp32_report.md`; run, logs, checkpoints, target cache and inference script: `phase-a/experiments/custom_teachers_student_20261210_01/`.
- **Scope:** No Student 2, quantization/QAT, TFLite, firmware or Renode work in this phase; no physical latency/energy claims.

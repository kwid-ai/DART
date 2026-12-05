# DART: Degradation-Aware Post-Distillation Refinement with Teacher-Agreement Rewards

Large language models can generate clinically rich physiotherapy case studies, but their computational cost limits deployment in resource-constrained clinical and educational environments.
DART compresses a domain-adapted teacher into a compact student in three phases. It measures where distillation damaged the student's representations (linear CKA between teacher and student hidden states), uses that signal to allocate LoRA rank during refinement, and keeps the teacher active as a KD and reward anchor.

```text
physio_use_cases.csv + splits.json
        |
        v
Phase 1: QLoRA teacher tuning                    (train.py)
        |
        v
Phase 2: hybrid KD into the student              (train.py)
        |
        v
Phase 3: refinement — CE + KD + reward-weighted  (refinement.py)
         likelihood, degradation-guided ranks
        |
        v
Ablation ladder + CMS evaluation                 (evaluate.py)
Bootstrap contrasts                              (stats.py)
Degradation-signal validation                    (degradation_validation.py)
LLM rater panel                                  (expert_eval.py)
```

## Repository layout

| Path | Contents |
|---|---|
| `hybrid-pipeline/shared.py` | Model pairs, configs, ablation ladder, dataset and split loading |
| `hybrid-pipeline/config.py` | Default hyperparameters for all three phases |
| `hybrid-pipeline/train.py` | Phase 1 (QLoRA teacher) and Phase 2 (distillation) |
| `hybrid-pipeline/refinement.py` | Phase 3 trainer, CKA/projection degradation scoring, rank allocation, reward |
| `hybrid-pipeline/baselines.py` | Direct-SFT baseline (B1) |
| `hybrid-pipeline/evaluate.py` | Generation, reference metrics, LLM judge, ClinicalMSKScore, ablation runner |
| `hybrid-pipeline/stats.py` | Paired bootstrap contrasts with Holm correction |
| `hybrid-pipeline/degradation_validation.py` | Intervention test, per-layer correlation, cross-metric agreement |
| `hybrid-pipeline/expert_eval.py` | Blinded rating sheets, LLM rater panel, agreement analysis, CMS weight fitting |
| `hybrid-pipeline/tracking.py` | Proxy/golden metric tracking during training |
| `ablations/<pair>/` | Results used in the paper: `results_summary.csv`, `contrasts.csv`, `manifest.json` |
| `degradation_validation/<pair>/` | Layer scores, intervention results, per-layer Spearman, score agreement |
| `expert_eval/<pair>/` | Rater sheets, blinding key, rubric, panel results, fitted CMS weights |

## Data

`physio_use_cases.csv` holds 404 MSK physiotherapy case studies over 124 clinical conditions (Physicase). `splits.json` fixes a split **grouped by condition** (seed 13, fractions 0.7/0.1/0.2 of conditions), so no condition appears in more than one split:

| Split | Cases | Conditions | Used for |
|---|---|---|---|
| train | 304 | 87 | Phases 1–3 training |
| calibration | 21 | 12 | Degradation (CKA) scoring |
| test | 79 | 25 | Evaluation (held out) |


## Model pairs

All three pairs share a tokenizer between teacher and student, so logit-level KD applies directly.

| Key | Teacher | Student | Compression (params) |
|---|---|---|---|
| `llama_3b_1b` | `meta-llama/Llama-3.2-3B-Instruct` | `meta-llama/Llama-3.2-1B-Instruct` | 2.6× |
| `qwen_3b_0.5b` | `Qwen/Qwen2.5-3B-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | 6.2× |
| `medgemma3` | `google/medgemma-1.5-4b-it` | `google/gemma-3-270m-it` | 16.0× |

## Phase 1: QLoRA teacher tuning

The teacher is adapted with 4-bit QLoRA: r=8, α=8, targets `q/k/v/o_proj`, lr 1e-4, 3 epochs, batch 1 with 8-step gradient accumulation, max length 1024, dropout 0.05, seed 42.

## Phase 2: Knowledge distillation

The student is trained against both the reference text and the tuned teacher (loaded in 8-bit):

```text
loss = alpha * KL(teacher_T || student_T) + (1 - alpha) * CE(labels, student)
```

with temperature τ=2.0, α=0.5, top-k=50 logit restriction, lr 5e-5, 3 epochs, grad-accum 6, warmup 50, seed 42. Cross-tokenizer KD is disabled by default (`allow_cross_tokenizer_kd=False`). `--base-teacher-student` also distils a student from the *untuned* teacher (A1b control).

## Phase 3: Post-distillation refinement

`RefinementTrainer` uses reward-weighted maximum likelihood, not RL with sampling:

```text
total_loss = CE + teacher_guidance_weight * KL(teacher || student) + beta * A * CE
reward R   = token_accuracy + agreement_weight * top1_agreement - kl_reward_weight * KL
```

### Degradation scoring and rank allocation

1. **Score layers.** For each student layer, CKA is computed between student and teacher hidden states on the calibration split. The degradation score is `1 - CKA`, min–max normalised to [0, 1]. A learned-projection alternative (`degradation_metric="projection"`, 1 − R²) is also available.
2. **Allocate rank.** The total rank budget is `B = r × L` over L layers. Each layer gets `r_min` plus a share of the remaining budget proportional to its score, clipped to [`r_min`=4, `r_max`=64]. Excess is redistributed, and largest-remainder rounding makes ranks sum exactly to B (`proportional_allocation`).
3. **Compare allocators.** Uniform, degradation, and random allocation all use the same budget. AdaLoRA starts at 1.5× rank and prunes towards the same target.

## Ablation ladder

Defined in `shared.ABLATION_CONFIGS`:

| Config | Description |
|---|---|
| `A0_tuned_teacher` | QLoRA-tuned teacher, evaluated directly |
| `A0b_base_teacher` | Untuned base teacher |
| `A1_distill_only` | Phase-2 student from the tuned teacher |
| `A1b_distill_from_base_teacher` | Phase-2 student from the untuned teacher |
| `B1_student_sft` | Base student, LoRA SFT only, budget- and epoch-matched |
| `R0_distill_plus_sft` | A1 + Phase-3 CE only |
| `R1_kd_guidance` | R0 + teacher KD |
| `R2_reward_accuracy` | R1 + reward weighting (accuracy reward) |
| `R3_reward_agreement` | R2 + agreement and KL reward terms |
| `R4_degradation_ranks` | R3 + CKA-guided rank allocation |
| `R4r_random_ranks` | R3 + random rank allocation |
| `C_adalora` | R3 with AdaLoRA allocation |
| `C_ted_lite` | R1 + TED-style per-layer projection alignment |

A0–A1b are single training runs (seed 42). B1 and R0–C use seeds 0, 1, 2.

## Evaluation

**Reference metrics** (`PipelineEvaluator`): answer NLL / perplexity, ROUGE-1/2/L, BERTScore (`distilbert-base-uncased`), and generation latency. Generation samples with temperature 0.7 and top-p 0.9.

**ClinicalMSKScore** (`AdvancedEvaluator`, default `--judge-mode compact`):
- **Judge call:** one structured call to the judge (`claude-sonnet-4-6`, temperature 0) per output.
- **Criteria:** rates five criteria on 1–5: clinical coherence, diagnostic accuracy, treatment completeness, patient safety, and clinical relevance. Ratings are rescaled by (s−1)/4.
- **Other outputs:** a holistic 0–100 overall score, plus unsafe and bias flags.

```text
base = (0.10*rougeL + 0.20*bert_f1 + 0.35*judge_criteria_mean + 0.35*judge_overall) / sum(weights present)
CMS  = base * (1 - 0.5 * judge_bias)
```

**Statistics** (`stats.py`): the unit of analysis is the test prompt, scored as the mean over samples and then over seeds. Twelve contrasts per pair are tested with a paired bootstrap (10,000 resamples), and p-values are Holm-corrected (`p_holm` column). Report `p_holm`, not `p_boot`.


## Degradation-signal validation

`degradation_validation.py` checks whether the CKA score predicts *adaptation benefit*, not just representational difference. All adaptation runs are CE-only, with no teacher terms.
- **`score`:** CKA, projection, depth, and Fisher scores per layer.
- **`intervene`:** adapts half the layers chosen by top-score, bottom-score, last-k depth, top-Fisher, and 5 random draws, all at the same budget. Then measures test-set answer NLL.
- **`per_layer`:** adapts each layer alone for 100 steps and reports the Spearman correlation between score and NLL gain.
- **Cross-metric agreement:** Spearman correlation between scoring methods (`score_agreement.csv`).

## LLM rater panel (`expert_eval`)

`expert_eval.py` builds a blinded sample (`key.csv` maps item IDs to systems) and has it rated with the rubric in `RUBRIC.md`: the five criteria plus an overall score on 1–5, and an unsafe flag.


## Running the pipeline

Run every command from the repository root as a module (`python -m hybrid-pipeline.<module>`). 

Environment variables:
- `HF_KEY`: Hugging Face token for gated models.
- `ANTHROPIC_API_KEY`: CMS judge and Claude rater.
- `OPENAI_API_KEY`: GPT rater.

### Step 1 — Train (Phases 1–3)

```bash
python -m hybrid-pipeline.train --pair llama_3b_1b --skip-phase2 --skip-phase3   # Phase 1 only (QLoRA teacher)
python -m hybrid-pipeline.train --pair llama_3b_1b --skip-phase1 --skip-phase3   # Phase 2 only (distillation)
python -m hybrid-pipeline.train --pair llama_3b_1b --skip-phase1 --skip-phase2 --skip-phase3 --base-teacher-student   # A1b control only
python -m hybrid-pipeline.train --pair llama_3b_1b --skip-phase1 --skip-phase2   # Phase 3 only
```

### Step 2 — Degradation-signal validation

```bash
python -m hybrid-pipeline.degradation_validation --pair llama_3b_1b --step all

# or one step at a time (add --seeds 0 1 2 for more intervention seeds)
python -m hybrid-pipeline.degradation_validation --pair llama_3b_1b --step score
python -m hybrid-pipeline.degradation_validation --pair llama_3b_1b --step intervene
python -m hybrid-pipeline.degradation_validation --pair llama_3b_1b --step per_layer
```

### Step 3 — Ablation ladder and CMS

```bash
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b --estimate-only    # count judge calls / cost first
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b --no-judge         # cheap first pass, no API cost
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b                    # full run: all configs x 3 seeds
# optional: --configs R0_distill_plus_sft R4_degradation_ranks  --seeds 0  --judge-limit 10  --k 3  --skip-nll

# Batch judging
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b --judge-batch --estimate-only && \
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b --judge-batch

# Re-run a single config/seed
python -m hybrid-pipeline.evaluate --pairs llama_3b_1b --k 1 --judge-batch --test-limit 10 --configs C_ted_lite --seeds 2

# All three pairs
python -m hybrid-pipeline.evaluate --pairs medgemma3 qwen_3b_0.5b llama_3b_1b --k 1 --judge-batch --test-limit 10

# Pull / re-pull batch judge results into results_summary.csv
python -m hybrid-pipeline.evaluate --pairs medgemma3 --judge-file ./models/ablations/medgemma3/per_sample.jsonl --judge-batch
python -m hybrid-pipeline.evaluate --pairs qwen_3b_0.5b --judge-file ./models/ablations/qwen_3b_0.5b/per_sample.jsonl --judge-batch --force-rejudge
```

### Step 4 — Bootstrap contrasts

```bash
python -m hybrid-pipeline.stats --per-sample models/ablations/medgemma3/per_sample.jsonl \
    --summary models/ablations/medgemma3/results_summary.csv \
    --metric clinical_msk_score judge_overall judge_criteria_mean answer_nll \
    --out models/ablations/medgemma3/contrasts.csv
```

### Step 5 — Proxy vs. golden training curves

```bash
python -m hybrid-pipeline.evaluate --pairs medgemma3 qwen_3b_0.5b llama_3b_1b --plot-proxy-golden

# single run
python -c "import sys; sys.path.insert(0,'hybrid-pipeline'); from evaluate import plot_proxy_vs_golden; \
plot_proxy_vs_golden('models/ablations/medgemma3/R4_degradation_ranks/seed0/refinement_meta.json')"
```

### Step 6 — Rater panel

```bash
SYSTEMS="A0_tuned_teacher A0b_base_teacher B1_student_sft R0_distill_plus_sft R2_reward_accuracy R4_degradation_ranks"

# LLM raters
python -m hybrid-pipeline.expert_eval llm_judge --per-sample models/ablations/qwen_3b_0.5b/per_sample.jsonl \
    --models sonnet=claude-sonnet-5 openai=gpt-5-mini --batch \
    --out expert_eval/qwen_3b_0.5b --systems $SYSTEMS

# Human raters: export blinded sheets, then send sheet_R*.csv + RUBRIC.md and keep key.csv private
python -m hybrid-pipeline.expert_eval export --per-sample models/ablations/medgemma3/per_sample.jsonl \
    --out expert_eval/medgemma3 --systems $SYSTEMS

# Analyse: inter-rater agreement, per-system means, rater-vs-judge correlation, fitted CMS weights
python -m hybrid-pipeline.expert_eval analyse --ratings expert_eval/medgemma3/sheet_*.csv \
    --key expert_eval/medgemma3/key.csv --per-sample models/ablations/medgemma3/per_sample.jsonl \
    --fit-weights expert_eval/medgemma3/cms_weights.json

# Optional: re-score CMS with fitted weights 
python -m hybrid-pipeline.evaluate --pairs medgemma3 --cms-weights expert_eval/medgemma3/cms_weights.json
```


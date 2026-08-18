## What is this about?
When a model says "I don't have feelings about that" or "This distresses me", do the model's internal representations also concur with such apathy or emotion? We test whether verbal self-reports of emotion in Llama-3.1-8B-Instruct are a transparent readout of internal representations, or whether the two dissociate under persona conditioning. Using difference-in-means directions for four emotions (distress, joy, sadness, calm), validated for stability, distinctness, and causal efficacy, we read out internal representation and verbal expression separately across 45 intensity-graded first-person scenarios under four personas: a default assistant, an emotionally expressive empath, a dispassionate analyst instructed to deny having feelings, and a base model. We find that internal representation tracks scenario intensity at statistically indistinguishable rates across personas, while verbal expression fans out sharply -- the analyst's reports do not track intensity despite its internal representation doing so as steeply as any other persona's. Re-extracting each emotion direction under every persona shows why this gap is possible: the directions themselves are the same to within estimation noise, both geometrically and functionally, transferring to steer effectively even under an adversarially different persona. Personas do not appear to change what is represented; they change how much of a shared representation is surfaced in words. This has a direct methodological consequence: verbal self-report alone is not a safe proxy for a model's internal emotional state.

### Experiments

1) E0: Generate samples, Extract and Validate emotion vectors under the asssistant persona
    - generate.py, extract.py, validate.py, plot_steering.py
2) E1: Persona Invariance + E2: Representation-Expression Gap
    - persona_invariance.py, plot_h1_h2.py, plot_h2.py
3) E3: Steering - cross-persona transfer and shared machinery
    - h4.py

## File structure

```
digiminds/
├── .gitignore
├── src/
│   ├── scenarios.py            # defines PERSONAS + SCENARIOS (shared config, not a pipeline step)
│   ├── generate.py             # step 1: generate raw text corpus from the model
│   ├── extract.py              # step 2: extract per-emotion steering vectors from the corpus
│   ├── validate.py             # step 3: validate vectors by steering generations + scoring
│   ├── plot_steering.py        # step 3b: plot validate.py's dose-response / heatmap results
│   ├── persona_invariance.py   # step 4: test whether vectors generalize across personas (E1/E2)
│   ├── h4.py                   # step 5: H4 — steer generations, compare across persona pairs
│   ├── plot_h1_h2.py           # step 4b: plot persona_invariance.py output (slopes, per-position)
│   └── plot_h2.py              # step 4c: alternate/expanded plotting of the E1/E2 data
├── emotion_extraction/
│   ├── extraction_corpus.parquet         # generate.py output (Llama)
│   ├── placebo.parquet                   # control corpus for placebo vectors
│   ├── library_emotion.pt                # extract.py output — Llama emotion vectors
│   ├── library_placebo.pt                # extract.py output — placebo/control vectors
│   ├── validation_steer_results.json     # validate.py output (Llama)
├── experiments/
│   ├── scenarios.parquet                 # scenarios.py --dump output
│   ├── e1_e2_data.parquet                # persona_invariance.py output (Llama)
└── results/
    ├── llama/   # figures from plot_h1_h2.py / plot_h2.py / plot_steering.py (Llama run)
```

## Implementation Details

| File | Role |
|---|---|
| `scenarios.py` | Defines `PERSONAS` (assistant / empath / analyst / base) and `SCENARIOS` (the intensity-graded prompts for E1E2). Imported by other scripts; can also be run standalone with `--dump` to write `scenarios.parquet`. |
| `generate.py` | Generates the raw text corpus the emotion vectors will later be extracted from, using the target model. Can also generate the placebo samples. |
| `extract.py` | Reads the corpus, runs it through the model, and extracts a steering vector per emotion per layer → saves as a `library_emotion*.pt` file. |
| `validate.py` | Loads the emotion library, applies each vector as a steering intervention during generation (coefficient sweep), and scores whether the intended emotion shows up more than others → saves `validation_steer_results*.json`. |
| `plot_steering.py` | Reads `validation_steer_results*.json` and plots dose-response curves / heatmaps of steering strength vs. emotion expression. |
| `persona_invariance.py` | Tests whether the extracted vectors "read" consistently across different personas (E1: representation at the scenario token, E2: expression at the response token) → saves `e1_e2_data*.parquet`. |
| `h4.py` | Hypothesis 4: uses steering vectors to compare generations across persona pairs directly → saves `h4_steered_generations.parquet`. |
| `plot_h1_h2.py` | Plots `e1_e2_data*.parquet`: representation vs. expression slopes by persona/intensity. |
| `plot_h2.py` | Expanded/alternate version of the H1/H2 plotting, with bootstrapped confidence intervals. |

## Suggested run order
Note that all scripts assume a kaggle environment - change file paths etc while porting to another.
```
1. scenarios.py        (optional: --dump to inspect the scenario set)
2. generate.py          → extraction_corpus_qwen.parquet
3. extract.py            → library_emotion_qwen.pt
4. validate.py            → validation_steer_results_qwen.json
5. plot_steering.py        → results/*/steer_*.png / .html
6. persona_invariance.py  → e1_e2_data_qwen.parquet
7. h4.py                    → h4_steered_generations.parquet
8. plot_h1_h2.py / plot_h2.py → results/*/slopes_*.png
```

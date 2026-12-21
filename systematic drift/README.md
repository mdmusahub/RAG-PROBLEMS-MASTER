# Systemic Drift Lab

A Gradio demo of **systemic drift** in a review-reply chatbot, how a company notices it, and how contrastive lifecycle tuning reduces it.

The bot is a T5 model that reads one customer review and writes a reply. The reply tone must match the review sentiment: a happy reply to a happy review, an apology to an unhappy one.

- **Model A** (`models/chat_model_a`): trained on standard phrasing only.
- **Model B** (`models/chat_model_b`): Model A continued with generation loss + 0.3 × supervised contrastive (SupCon) loss, on standard + drift-style data.

## The story the UI tells

0. **The problem.** (a) Model A is healthy on standard traffic. (b) Users change how they write (slang, emoji, sarcasm); their embeddings land away from the standard clusters. (c) A company sees this late: a label-free input alarm fires first, the headline wrong-reply rate follows, user feedback comes last. The week-by-week view is a **simulated replay**.
1. How drift appears in numbers.
2. The same input through Model A (before) and Model B (after).
3. The contrastive lifecycle per epoch: anchor, positives (pulled), negatives (pushed).
4. The SupCon math with an interactive toy.
5. Before vs after: the same monitor run on Model B.

## Data and honest evaluation

- `generate_chat_dataset.py` makes the base data (`data_chat/chat_*.csv`): standard and drift-style reviews with templated replies.
- `gen_candidates.py` makes a pool of 880 novel queries (new subjects, new slang/emoji templates, sarcasm), deduped against all base data. Each row has a `split`:
  - `train` (276 rows): used to tune Model B, as "production-flagged, labeled" samples.
  - `held_subj` (184): unseen subjects, seen phrasing templates.
  - `held_tmpl` (420): unseen phrasing templates (hardest).
- Every pool statistic in the app uses **held-out rows only**. The training script asserts that no held-out text is in the training data. Reference-set results for Model B are a forgetting check, not a headline.

## Results (single seed 42)

Wrong-tone replies:

| Set | Model A | Model B |
|---|---|---|
| standard reference | 0% | 0% |
| drift reference (B trained on this style) | 34% | 0% |
| held_subj | 50.5% | 0.0% |
| held_tmpl | 52.9% | 33.3% |

On new phrasings Model B is **not clean**. The input alarm also still fires on held-out queries for Model B (see Limitations).

## Run order

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python generate_chat_dataset.py
python train_chat_model_a.py        # writes the Model A weights; move or copy them to models/chat_model_a
python gen_candidates.py            # before training: snapshots embed this pool
python train_chat_lifecycle.py      # models/chat_model_b + snapshots/ (about 15 min on CPU)
python analysis.py                  # demo_data/bundle.json, demo_data/pool_predictions.csv
python app.py
```

`train_chat_lifecycle.py` copies any existing `models/chat_model_b` to `models/chat_model_b_old` first. `analysis.py` prints a data-overlap check and an A vs B table.

## Files

- `geometry.py`: sentiment axis basis, projection, score, keyword tone check.
- `analysis.py`: runs both models, computes metrics and the monitor, curates queries.
- `embedding_tab.py`, `app.py`: the UI.
- `_archive/`: older classifier scripts, data and models (kept, not used).

## Limitations

- **Simulated replay.** The week-by-week view assumes a drift ramp to 60% over 12 weeks, 10% of users reporting, and a 2-week feedback lag. Error and flag rates behind it are measured; the traffic is not real.
- **Templated, synthetic data.** Reviews and replies come from templates. Held-out rows reuse some structure, so real-world generalization is likely worse.
- **Input alarm does not clear for Model B.** The alarm flags queries far from standard-text neighbours. Tuning separated the sentiments (class distance grew) but did not pull slang next to standard text, so held-out queries still look unusual. Re-fitting the baseline on the tuned reference set still flagged 77% to 91% of held-out queries.
- **No ablation.** Model B changes data and loss at once, so the effects are not separated.
- **Single seed.** Small gaps could be noise.
- **Keyword tone check.** Reply correctness is judged by keyword matching.
- **2D projections lose information.** Read them with the numbers.
- **Curated examples.** The 20 showcase queries and the edge-case table favour queries where Model A fails; the bars and tables of rates use all held-out rows.

## References

Khosla et al. 2020 (SupCon) · Wang & Isola 2020 · Gao et al. 2021 (SimCSE) · Cha et al. 2021 (Co2L).

## License

MIT

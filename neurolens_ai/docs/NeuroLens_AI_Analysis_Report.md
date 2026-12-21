# NeuroLens AI

## Formal Analysis Report: Statistics, PSI, MMD, Alerts, and Page Functionality

**Project:** NeuroLens AI - Black Box AI Debugging and Distribution Monitoring

**Analysis datasets:**

- Reference: `data/support_reference_demo.csv`
- Current: `data/support_current_demo.csv`

**Analysis date:** 21 September 2026
**Last updated:** 24 September 2026 (see "Update note" below)

> **Live calculation note:** The PSI, MMD, and Perplexity pages now render the
> substituted values from the active datasets at runtime. The values below are
> a worked example for the demo files; uploaded Reference/Current files can
> produce different values automatically.

> **Update note (24 September 2026):** Several app behaviors changed after this
> report's original analysis date. The worked numeric example in Sections 3-7
> is still accurate and reproducible, but it now requires **manually uploading**
> `support_reference_demo.csv` / `support_current_demo.csv` in the Input Drift
> Monitor page — the app no longer auto-loads any sample data. See Section 12
> ("Changes Since the Original Analysis") for the full list of what changed.

---

## 1. Executive Summary

NeuroLens AI compares a stable reference dataset with a newer current dataset. In this demonstration, the reference dataset contains normal customer-support questions, while the current dataset contains many technical-support and failure-related questions.

The comparison produced:

| Metric         | Result | Interpretation            |
| -------------- | -----: | ------------------------- |
| Reference rows |     20 | Baseline sample size      |
| Current rows   |     20 | New sample size           |
| PSI            | 4.6804 | Significant shift         |
| MMD            | 0.1631 | CRITICAL drift            |
| Alerts         |      2 | PSI and MMD alerts raised |

The main reason for the high PSI is that `tech_support` increased from **0%** in the reference data to **50%** in the current data. The MMD result is critical because the meaning and wording of the current queries are substantially different from the reference queries in embedding space.

---

## 2. Dataset Format

The demo files (`support_reference_demo.csv` / `support_current_demo.csv`) use these columns,
and the worked example in Sections 3-7 refers to them by these names:

| Column       | Meaning                               | Used by                                        |
| ------------ | ------------------------------------- | ---------------------------------------------- |
| `query`    | Customer or user sentence             | MMD, embeddings, RAG-related analysis          |
| `category` | Query type or support category        | PSI                                            |
| `value`    | Numeric score associated with the row | Descriptive statistics and distribution charts |

The header row is not counted as data. Therefore, each file has:

```text
n = 20 data rows
```

> **Column names are no longer required to match exactly (as of 24 September 2026).**
> The app now **auto-detects column roles** from any uploaded CSV: the first
> numeric column becomes `value`, the text column with the fewest distinct
> values becomes `category` (PSI), and the more varied text column becomes
> `query` (MMD/embeddings). A CSV needs at least one numeric column and at
> least two non-numeric columns for this to work. After upload, the Input
> Drift Monitor page shows exactly which original column was mapped to which
> role. `support_reference_demo.csv` / `support_current_demo.csv` already use
> the canonical names, so they auto-detect the same way described here.

### Correct upload order

In the Drift Monitor page:

1. Upload `support_reference_demo.csv` in the **reference** uploader.
2. Upload `support_current_demo.csv` in the **current** uploader.
3. Click **Run drift analysis**.

> **Upload is now mandatory (as of 24 September 2026).** Earlier, the app
> silently fell back to bundled sample files (`data/reference.csv` /
> `data/current.csv`, 200 rows each — a different pair from the demo files
> above) whenever nothing was uploaded. That automatic fallback has been
> removed everywhere: the Drift Monitor, PSI Analyzer, MMD Analyzer, and
> Embedding Explorer now show only an "Upload a Reference CSV and a Current
> CSV" prompt and no data at all until both files are uploaded.

---

## 3. Complete Numeric Values

### 3.1 Reference `value` values

```text
0.82, 0.91, 1.24, 1.38, 1.55,
1.72, 1.31, 1.48, 1.86, 1.63,
1.57, 1.44, 1.27, 1.06, 1.94,
1.36, 1.69, 1.18, 1.12, 0.74
```

### 3.2 Current `value` values

```text
3.82, 4.21, 3.67, 3.44, 3.18,
3.06, 2.74, 3.29, 4.05, 3.91,
2.22, 2.86, 3.12, 2.63, 2.47,
2.98, 4.36, 3.73, 3.58, 2.51
```

---

## 4. Descriptive Statistics

The Drift Monitor calculates statistics for the numeric `value` column.

### 4.1 Reference statistics

| Statistic                     |                  Calculation/result |
| ----------------------------- | ----------------------------------: |
| Count (`n`)                 |                                  20 |
| Sum                           |                             27.2700 |
| Mean                          |      27.2700 / 20 =**1.3635** |
| Median                        | (1.36 + 1.38) / 2 =**1.3700** |
| Minimum                       |                                0.74 |
| Maximum                       |                                1.94 |
| Range                         |       1.94 - 0.74 =**1.2000** |
| Population variance           |                    **0.1041** |
| Population standard deviation |      sqrt(0.1041) =**0.3227** |

Mean formula:

```text
mean = sum(values) / n
mean = 27.2700 / 20
mean = 1.3635
```

Variance formula used by the application:

```text
variance = mean((x_i - mean)^2)
```

Standard deviation:

```text
std_dev = sqrt(variance)
std_dev = sqrt(0.1041)
std_dev = 0.3227
```

### 4.2 Current statistics

| Statistic                     |                  Calculation/result |
| ----------------------------- | ----------------------------------: |
| Count (`n`)                 |                                  20 |
| Sum                           |                             65.8300 |
| Mean                          |      65.8300 / 20 =**3.2915** |
| Median                        | (3.18 + 3.29) / 2 =**3.2350** |
| Minimum                       |                                2.22 |
| Maximum                       |                                4.36 |
| Range                         |       4.36 - 2.22 =**2.1400** |
| Population variance           |                    **0.3609** |
| Population standard deviation |      sqrt(0.3609) =**0.6007** |

### 4.3 What the statistics show

The current average value increased from **1.3635** to **3.2915**. The difference is:

```text
3.2915 - 1.3635 = 1.9280
```

The current standard deviation also increased from **0.3227** to **0.6007**. This means the current values are both higher and more spread out than the reference values.

### 4.4 Mode note

All values in both demo files are unique. Statistically, a dataset with no repeated value has no mode. The current UI's simple mode helper displays the first available value when all values are unique; that displayed value should therefore not be interpreted as a meaningful repeated mode.

---

## 5. PSI: Population Stability Index

### 5.1 What PSI measures

PSI measures how much a categorical distribution changed between reference and current data. In this application, PSI is calculated on the **`category` column**, not directly on the numeric `value` column.

Formula:

```text
PSI = sum((Current% - Reference%) * ln(Current% / Reference%))
```

A small epsilon value is used when a category has zero observations, so the logarithm and division remain defined.

For this report, percentages are converted to decimal proportions before using the formula. For example, 25% becomes
`0.25` and 15% becomes `0.15`.

### 5.2 Category counts and percentages

| Category               | Reference count |    Reference % | Current count |      Current % |
| ---------------------- | --------------: | -------------: | ------------: | -------------: |
| `account_management` |               5 |            25% |             3 |            15% |
| `billing`            |               4 |            20% |             3 |            15% |
| `general_inquiry`    |               6 |            30% |             2 |            10% |
| `product_info`       |               5 |            25% |             2 |            10% |
| `tech_support`       |               0 |             0% |            10 |            50% |
| **Total**        |    **20** | **100%** |  **20** | **100%** |

### 5.3 PSI contribution by category

| Category               | PSI contribution |
| ---------------------- | ---------------: |
| `account_management` |           0.0511 |
| `billing`            |           0.0144 |
| `general_inquiry`    |           0.2197 |
| `product_info`       |           0.1374 |
| `tech_support`       |           4.2577 |
| **Total PSI**    | **4.6804** |

### 5.3.1 Complete substitution into the PSI formula

The calculation for each category is:

```text
account_management:
(0.15 - 0.25) * ln(0.15 / 0.25)
= (-0.10) * ln(0.60)
= 0.05108256

billing:
(0.15 - 0.20) * ln(0.15 / 0.20)
= (-0.05) * ln(0.75)
= 0.01438410

general_inquiry:
(0.10 - 0.30) * ln(0.10 / 0.30)
= (-0.20) * ln(0.333333)
= 0.21972246

product_info:
(0.10 - 0.25) * ln(0.10 / 0.25)
= (-0.15) * ln(0.40)
= 0.13744361
```

For `tech_support`, the reference count is zero. The application replaces the zero reference proportion with its small
epsilon value `0.0001`:

```text
tech_support:
(0.50 - 0.0001) * ln(0.50 / 0.0001)
= 0.4999 * ln(5000)
= 4.25774488
```

Finally, all category contributions are added:

```text
PSI = 0.05108256
      + 0.01438410
      + 0.21972246
      + 0.13744361
      + 4.25774488

PSI = 4.68037761
PSI rounded to four decimals = 4.6804
```

The largest contribution is from `tech_support`:

```text
Reference tech_support = 0 / 20 = 0%
Current tech_support = 10 / 20 = 50%
```

That is a major categorical distribution change.

### 5.4 PSI result and thresholds

The configured PSI thresholds are:

| PSI range          | Risk label        |
| ------------------ | ----------------- |
| PSI < 0.10         | Low shift         |
| 0.10 <= PSI < 0.25 | Moderate shift    |
| PSI >= 0.25        | Significant shift |

Actual result:

```text
PSI = 4.6804
Risk level = Significant shift
```

Therefore, the current dataset has a **very significant categorical shift** compared with the reference dataset.

---

## 6. MMD: Maximum Mean Discrepancy

### 6.1 What MMD measures

MMD compares two distributions in embedding/vector space. In NeuroLens AI, each sentence in the `query` column is converted into an embedding vector using the configured embedding service. MMD then compares the reference sentence vectors with the current sentence vectors.

MMD does not use the 3D visualization projection for its calculation. The calculation uses the original embedding vectors.

The application uses an RBF/Gaussian kernel:

```text
k(x, y) = exp(-gamma * ||x - y||^2)
```

MMD squared is estimated using the reference-reference, current-current, and reference-current kernel similarities:

```text
MMD^2 = mean(K_reference_reference)
      + mean(K_current_current)
      - 2 * mean(K_reference_current)
```

Then:

```text
MMD = sqrt(MMD^2)
```

### 6.2 Actual MMD calculation

| MMD output                |               Value |
| ------------------------- | ------------------: |
| Reference samples (`m`) |                  20 |
| Current samples (`n`)   |                  20 |
| MMD squared               |           0.0266015 |
| MMD                       | **0.1630997** |
| Gamma                     |           0.2831873 |
| Drift status              |  **CRITICAL** |

### 6.3 MMD thresholds

| MMD range          | Status   |
| ------------------ | -------- |
| MMD < 0.05         | NORMAL   |
| 0.05 <= MMD < 0.15 | WARNING  |
| MMD >= 0.15        | CRITICAL |

Actual result:

```text
MMD = 0.1631
MMD >= 0.15
Drift status = CRITICAL
```

This means the semantic distribution of current queries is materially different from the reference query distribution.

### 6.4 Why MMD is critical for these files

The reference file mostly contains normal questions such as documentation, plan features, password reset, invoices, and account management. The current file contains many issue-oriented queries such as API failures, crashes, sync errors, missing data, and page loading problems.

PSI detects the visible category shift. MMD detects the deeper sentence/meaning shift after converting the queries into embeddings.

---

## 7. Alerts and Final Interpretation

The Drift Monitor raises two alerts for this run:

1. Input drift alert because PSI is above the configured PSI flag threshold.
2. Distribution shift alert because MMD is above the configured MMD flag threshold.

Configured alert thresholds:

```text
PSI flag threshold = 0.10
PSI block threshold = 0.25
MMD flag threshold = 0.05
MMD block threshold = 0.15
```

The current run exceeds both block-level thresholds:

```text
PSI: 4.6804 > 0.25
MMD: 0.1631 > 0.15
```

Formal conclusion:

> The current customer-support data has undergone a severe distribution change. Technical-support queries are newly dominant, numeric values are higher and more dispersed, and sentence embeddings show critical semantic drift. The monitoring system correctly labels PSI as Significant shift, MMD as CRITICAL, and raises two alerts.

---

## 8. Application Page Functionality

### 8.1 Overview

The Overview page is the executive dashboard.

It shows:

- Total tracked requests
- Requests created today
- Average PSI
- Average MMD
- Active alerts
- Number of blocked outputs
- A 3D system pipeline overview
- A probability example for blocked requests
- Links/starting guidance for the main workflows

This is the best page to start a presentation because it summarizes the system before showing the technical details.

### 8.2 Drift Monitor

This is the main reference-versus-current comparison page, and the **only page where
files are uploaded** — every other analyzer page reads whatever was uploaded here.

It accepts two CSV files with **any column names**: it auto-detects which column is
numeric (`value`), which repeats often (`category`), and which varies per row (`query`).
Nothing is shown until both files are uploaded — there is no bundled-sample fallback.
It then:

- Loads, auto-detects columns for, and validates both datasets
- Shows which original column name was mapped to each role
- Computes categorical PSI from the detected `category` column
- Computes embedding-based MMD from the detected `query` column
- Shows PSI and MMD gauges
- Shows category/bin distribution charts
- Shows descriptive statistics for `value`, now with a **shape graph for every
  statistic** (mean's running-average convergence, median's sorted-rank line,
  mode's frequency bars, range's min-max span, variance's `(x-mean)²` parabola,
  std_dev's `sqrt(variance)` curve — each with the live data points marked on it)
- Shows reference/current distribution overlays
- Persists results in SQLite
- Raises alerts when thresholds are exceeded

For this report, this page produced PSI `4.6804`, Significant shift, MMD `0.1631`, and
CRITICAL status, when `support_reference_demo.csv` / `support_current_demo.csv` were
uploaded manually.

### 8.3 PSI Analyzer

The PSI Analyzer is a focused PSI teaching and diagnostic page. Like Drift Monitor, it
shows nothing until a Reference/Current CSV pair has been uploaded there — it no longer
runs on bundled sample data.

It provides:

- PSI formula
- Configurable risk bands
- A `(ratio - 1) × ln(ratio)` shape graph showing the normalized PSI-contribution curve,
  with every live category's actual ratio marked on it
- PSI calculation on the active uploaded data
- Custom comma-separated category input
- PSI gauge
- Reference-versus-current distribution chart
- Per-category PSI contribution waterfall
- Detailed per-bin table
- PSI history over time

Use this page when explaining why a specific category, especially `tech_support`, caused the high PSI.

### 8.4 MMD Analyzer

The MMD Analyzer is a focused semantic drift page. It also requires an uploaded
Reference/Current CSV pair before showing any data.

It provides:

- MMD formula
- RBF kernel explanation, with an illustrative `k = exp(-γ‖x-y‖²)` shape graph (γ = 1.0)
- A second, **live** kernel-shape graph using the run's actual median-heuristic γ, with
  a sample of real Reference×Current embedding pairs plotted on the curve
- Median-heuristic gamma explanation
- MMD calculation on the active uploaded query text
- Custom reference/current text inputs
- MMD gauge
- MMD squared value
- Gamma value
- Sample sizes
- MMD history over time

Use this page to explain that MMD compares sentence distributions in embedding space, not just exact words.

### 8.5 Embedding Explorer

The Embedding Explorer makes sentence meaning visible. It requires an uploaded
Reference/Current CSV pair (like the pages above), and now also requires an explicit
**"▶ Generate embeddings for active data"** button click — nothing is embedded or
plotted automatically just from uploading data, to avoid unnecessary encoding work.

It provides:

- Cosine-similarity-vs-angle and Euclidean-distance (`|a-b|`) shape graphs, always
  visible in the "Definitions used here" panel
- Reference and current query embeddings, once generated
- Interactive 2D PCA visualization (the page always uses the 2D projection; a 3D
  view is not wired up in the current build)
- A **"🔍 Nearest neighbors — search by meaning"** panel: pick any active query,
  see its real cosine-similarity top-K nearest neighbors in a table, and see both
  the searched query and its neighbors highlighted with arrows on the PCA plot
- Optional user-entered text point ("Trace one user query"), added as a gold point
- Cosine similarity between two selected texts
- Euclidean distance between two selected texts

PCA is used only for visualization. MMD continues to use the original vectors.

### 8.6 RAG Explorer

The RAG Explorer demonstrates the knowledge-retrieval workflow.

It provides:

- Suggested questions about PSI, MMD, cosine similarity, perplexity, and the output gate
- Custom user questions
- Retrieved document chunks
- Similarity score for each retrieved chunk
- Generated answer
- Demo or live provider badge

In demo mode, the system uses a deterministic response path. A real provider can be enabled through environment configuration.

### 8.7 Logprob Analyzer

The Logprob Analyzer explains token-level model confidence.

It provides:

- Probability-to-logprob conversion
- Formula `logprob = ln(probability)`
- A `y = ln(P)` shape graph, shown twice: once as the plain theoretical curve, and
  once per run with that run's actual (probability, logprob) token points marked on it
- A "Why convert to logprob at all?" panel explaining the product-to-sum log identity
  (multiplying many probabilities underflows; summing logprobs does not)
- Token-level table
- Bar chart of logprob values
- Demo-generated output or manually entered probabilities

A logprob close to zero indicates a high probability token. A more negative logprob indicates a lower probability token. Logprob is not a correctness score.

### 8.8 Perplexity Analyzer

The Perplexity Analyzer measures output predictability.

It provides:

- Perplexity formula and thresholds
- A `y = exp(-x)` shape graph (x = `-avg logprob`), plain and then with the live run's
  point marked
- A "Math intuition" panel deriving perplexity step by step: why a sequence's
  probability is a product, why multiplying probabilities underflows, why summing
  logprobs instead is equivalent and stable, and why perplexity is secretly the
  geometric mean of `1/P_i`
- A live "same answer, seen as a product" card recomputing that geometric mean
  directly from the run's probabilities, to numerically confirm it matches
- Demo-generated response analysis
- Manual probability input
- Perplexity gauge
- Predictability label
- Perplexity history

Formula:

```text
perplexity = exp(-average(logprob))
```

Perplexity measures predictability, not truthfulness or correctness.

### 8.9 Output Gate

> **Hidden from the workspace as of 24 September 2026.** The Output Gate section is
> commented out of `pages/workspace.py`'s section list at the user's request; the page's
> code in `pages/output_gate.py` is untouched and the section can be restored by
> uncommenting that one line. The description below still reflects what it does when
> re-enabled.

The Output Gate runs a query through the LangGraph workflow and makes a final rule-based decision.

It shows:

- Selected workflow: RAG, INPUT_ANALYSIS, OUTPUT_ANALYSIS, or FULL_ANALYSIS
- PSI, MMD, perplexity, cosine, and Euclidean signals when available
- Composite quality score
- PASS, FLAG, or BLOCK decision
- Reasons for the decision
- Live 3D pipeline showing which nodes ran
- Final generated response
- Alerts raised during the run

This page demonstrates the end-to-end AI observability pipeline.

### 8.10 Alert Center

> **Hidden from the workspace as of 24 September 2026.** Same as the Output Gate above:
> commented out of `pages/workspace.py`'s section list at the user's request, code in
> `pages/alert_center.py` untouched, restorable by uncommenting that one line.

The Alert Center stores and manages operational alerts.

It provides:

- Open alert count
- Alert severity
- Alert type
- Alert message
- Filter controls
- Acknowledge or resolve actions
- Persistent alert history from SQLite

For the current demo dataset, the Drift Monitor raises two alerts: one for PSI input drift and one for MMD distribution shift.

## 9. Dynamic Formula Display

The analyzer pages display the actual substituted values for the active data,
not only a fixed example. If a user uploads a new Reference/Current pair in
the Drift Monitor, the session-state datasets are used by the PSI and MMD
pages and all displayed values are recalculated.

### 9.1 PSI display

For every category `i`, the page displays:

```text
reference_pct_i = reference_count_i / total_reference_rows
current_pct_i   = current_count_i / total_current_rows
contribution_i  = (current_pct_i - reference_pct_i)
                  * ln(current_pct_i / reference_pct_i)
PSI              = contribution_1 + contribution_2 + ... + contribution_n
```

The live view includes each category's counts, percentages, contribution, and
the total PSI. A zero percentage is replaced with epsilon `0.0001` only inside
the division and logarithm, preventing an undefined calculation.

### 9.2 MMD display

The page converts every `query` into an embedding and displays the actual
kernel-term substitution:

```text
k(x, y) = exp(-gamma * ||x - y||^2)

MMD^2 = within_reference + within_current - 2 * between_samples
MMD   = sqrt(MMD^2)
```

The displayed `within_reference`, `within_current`, and `between_samples`
values are calculated from the current embedding matrices. The sample sizes
`m` and `n`, median-heuristic `gamma`, MMD squared, MMD, and status are also
updated for every run.

### 9.3 Perplexity display

For model-output tokens, the page now shows each input probability and its
derived log probability:

```text
logprob_i = ln(probability_i)
average_logprob = (logprob_1 + ... + logprob_n) / n
perplexity = exp(-average_logprob)
```

The generated/manual probabilities, token-level `ln(p)` values, average
logprob, token count, perplexity, and predictability label are all rendered
from the current run. Perplexity is a predictability metric, not a truth or
correctness score.

### 9.4 Formula shape graphs (added 24 September 2026)

Every formula page now plots the **shape of its own function**, not just the formula
text and a live substituted-values calculation. Each graph shows the theoretical curve
of the formula, and — where it makes sense — the current run's actual data points
marked on top of that curve, so a viewer can see exactly where their numbers fall.

| Page                 | Formula graphed                         | Live points marked?              |
| -------------------- | ---------------------------------------- | --------------------------------- |
| Logprob Analyzer      | `y = ln(P)`                              | Yes — every token's (P, logprob) |
| Perplexity Analyzer   | `y = exp(-x)`, `x = -avg logprob`        | Yes — the run's (x, perplexity)  |
| PSI Analyzer          | `y = (ratio-1) × ln(ratio)` (normalized) | Yes — every live category        |
| MMD Analyzer          | `k = exp(-γ‖x-y‖²)` (illustrative γ=1, then live γ) | Yes — sampled embedding pairs |
| Embedding Explorer    | `cosine` vs. angle; `euclidean(a,b) = \|a-b\|` (1D) | No — theoretical shape only |
| Drift Monitor (stats) | Running average (mean); sorted-rank line (median); frequency bars (mode); min-max span (range); `(x-mean)²` parabola (variance); `sqrt(x)` (std_dev) | Yes — this run's actual `value` column |

---

## 10. Presentation Script

A short formal explanation for a presentation is:

> NeuroLens AI compares reference and current AI input data. PSI measures categorical distribution change, while MMD measures semantic distribution change in embedding space. In our experiment, technical-support queries increased from 0% to 50%, causing PSI to reach 4.6804 and the risk label to become Significant shift. The sentence embeddings also changed enough for MMD to reach 0.1631, which is above the CRITICAL threshold of 0.15. The system therefore raised two alerts and provides detailed visual evidence through the Drift Monitor, PSI Analyzer, MMD Analyzer, and Embedding Explorer pages (Output Gate and Alert Center also cover this, when re-enabled — see Section 12).

---

## 11. Important Interpretation Notes

- PSI in the current monitoring workflow uses the `category` column.
- MMD uses embeddings generated from the `query` column.
- The `value` column is used for descriptive statistics and distribution visualization.
- `n = 20` means 20 data rows; the CSV header is not included.
- A zero reference category is handled with a small epsilon so PSI remains mathematically defined.
- MMD values depend on the embedding backend and model. The reported value was calculated by the project's configured embedding service.
- The demo data intentionally creates a strong shift so the charts and alerts are easy to demonstrate.
- Column names no longer need to match `query`/`category`/`value` exactly — they are auto-detected from any uploaded CSV (Section 2).
- No page auto-loads sample data anymore; every analyzer page requires an upload in Input Drift Monitor first.
- Output Gate and Alert Center are currently hidden from the workspace UI, though their code and functionality are unchanged (Section 12).

---

## 12. Changes Since the Original Analysis (24 September 2026)

This section summarizes everything that changed in the app after this report's original
analysis date (21 September 2026), so the rest of the document can be read as the
historical baseline plus this changelog on top of it.

1. **Bundled-sample fallback removed.** Drift Monitor, PSI Analyzer, MMD Analyzer, and
   Embedding Explorer previously ran automatically on bundled files
   (`data/reference.csv` / `data/current.csv`, 200 rows) whenever nothing was uploaded.
   They now show only an upload prompt and no data until a Reference CSV and a Current
   CSV are both uploaded in Input Drift Monitor.
2. **Dynamic column auto-detection.** Uploaded CSVs no longer need columns literally
   named `query`, `category`, `value`. The app detects the numeric column (`value`),
   the lower-cardinality text column (`category`), and the higher-cardinality text
   column (`query`) automatically, and shows the detected mapping.
3. **Output Gate and Alert Center hidden.** Both sections are commented out of
   `pages/workspace.py`'s section list at the user's request. Their code
   (`pages/output_gate.py`, `pages/alert_center.py`) is unchanged and each can be
   restored by uncommenting one line.
4. **Embedding Explorer now requires an explicit "Generate embeddings" click**, instead
   of embedding the entire active dataset automatically on page load.
5. **New "🔍 Nearest neighbors — search by meaning" feature** on Embedding Explorer:
   pick any active query, see its real cosine-similarity top-K neighbors in a table,
   and see them highlighted on the PCA plot.
6. **Formula shape graphs added across every formula page** (see Section 9.4) — each
   formula's own function is now plotted, with live data points marked on it where
   applicable, in addition to the existing formula text and substituted-values display.
7. **Math-intuition panels added** to the Logprob Analyzer ("why convert to logprob at
   all?") and Perplexity Analyzer ("why we sum logprobs, not multiply probabilities"),
   explaining the underflow problem and the log-sum identity that avoids it.

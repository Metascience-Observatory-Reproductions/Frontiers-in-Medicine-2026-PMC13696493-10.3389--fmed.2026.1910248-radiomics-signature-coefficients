# Reproducing data in "Multi-sequence magnetic resonance imaging radiomics integrated with clinical features predicts pelvic lymph node metastasis in cervical cancer: a retrospective-prospective cohort study" with a random number generator

**Summary**

- The 12 values in the "Std. coeff." column of Table 2 (p. 6 of the article) are reproduced to the printed three decimals by 12 consecutive draws of NumPy's `default_rng(11)` normal generator, scaled by 0.35 (12 of 12 cells).
- The recipe is `0.35 * rng.standard_normal(24)[12:]`: stream positions 12-23, after 12 draws that are not used by any printed value.
- The paper presents the column as the "standardized coefficient" of a 12-feature radiomics signature fitted by LASSO logistic regression in real patients. It does not mention simulation, a random seed or generated values. Figure 5 plots the same 12 values as bars.
- No other column of Table 2, and no column of Tables 3, 4 and 6, matches a generator in the screen (Tables 5 and 7 have too few rows to screen).

## Paper

Wanqing Gong, Xiaoyi Liu, Mengli Wang, Xiaowen Hu, Guangping Yan, Kun Liu, Yongxin Li, Tingting Zhang. "Multi-sequence magnetic resonance imaging radiomics integrated with clinical features predicts pelvic lymph node metastasis in cervical cancer: a retrospective-prospective cohort study". *Frontiers in Medicine* 13, article 1910248 (2026). DOI: [10.3389/fmed.2026.1910248](https://doi.org/10.3389/fmed.2026.1910248). Europe PMC: [PMC13696493](https://europepmc.org/article/PMC/PMC13696493).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table

Table 2, "Selected radiomics signature and summary statistics in the validation cohort", lists 12 radiomics features with columns Feature, Seq., Class, ICC, Std. coeff., LNM-, LNM+ and Direction. The footnote defines "Std. coeff., standardized coefficient". What the paper says about it:

- Methods: "The remaining standardized features entered a nested feature-selection framework in the training cohort, and least absolute shrinkage and selection operator logistic regression was used to derive a parsimonious radiomics signature."
- Results: "Subsequent redundancy reduction and nested least absolute shrinkage and selection operator modeling yielded a compact 12-feature signature spanning first-order, shape, and texture classes across T2-weighted, ADC, DCE, and T1-weighted sequences (Table 2)."
- Results, "Interpretability and subgroup analyses": "Features with the largest standardized coefficients were predominantly texture-based descriptors, implying that spatial complexity, gray-level inhomogeneity, and perfusion-related irregularity were closely associated with nodal spread."
- Figure 5 caption: "Distribution of the radiomics signature score and standardized weights of the selected radiomics features."
- Data availability: "The raw data supporting the conclusions of this article will be made available by the authors, without undue reservation."

The article XML contains no "simulat", "synthetic", "illustrative" or "seed". Its uses of "random" describe the intraclass correlation model, a random subset re-segmented for reproducibility, and random data splitting.

## Finding

The complete program (plain generating code; the 12 feature names are Table 2's own row labels):

```python
import numpy as np

features = [
    "original_glcm_Correlation", "original_glszm_LargeAreaEmphasis",
    "original_glrlm_LongRunHighGrayLevelEmphasis", "original_firstorder_Kurtosis",
    "original_glcm_Imc1", "original_firstorder_Entropy", "original_ngtdm_Coarseness",
    "original_shape_Sphericity", "original_glcm_Contrast", "original_glszm_ZoneVariance",
    "original_glrlm_RunVariance", "original_firstorder_10Percentile",
]

rng = np.random.default_rng(11)
z = rng.standard_normal(24)          # draws 0-11 are consumed first and not used
std_coeff = 0.35 * z[12:24]          # normal, mean 0, sd 0.35

for name, c in zip(features, std_coeff):
    print(f"{name:45s} {c:.3f}")
```

- **Distribution:** normal, mean 0, standard deviation 0.35 (`rng.normal(0, 0.35, 24)[12:]` gives the same numbers).
- **Stream positions:** 12-23 of the `default_rng(11)` standard-normal stream, in table order (row 1 is draw 12). Positions 0-11 are not used by any value in the paper's tables (`checks.py`, section 2).
- **Derived columns:** none found. Direction, LNM- and LNM+ do not come from these draws; Direction follows the sign of the coefficient in 12 of 12 rows (`checks.py`, section 1).
- **Rounding:** the printed value is the generated value rounded to three decimals; the largest difference is 4.75e-04, below the half-step of 5.00e-04.
- **Disclosure:** the paper does not say these values were simulated or randomly generated.

Run `python replay.py`; it prints `12 of 12 cells reproduced.` and writes `compare.csv`.

## Published vs generated values

<table>
<tr><th rowspan="2">#</th><th rowspan="2">Feature</th><th rowspan="2">Seq.</th><th colspan="2">Std. coeff.</th><th rowspan="2">difference</th></tr>
<tr><th>published</th><th>generated (3 decimals)</th></tr>
<tr><td>1</td><td><code>original_glcm_Correlation</code></td><td>ADC</td><td>0.238</td><td>0.238</td><td>-1.32e-04</td></tr>
<tr><td>2</td><td><code>original_glszm_LargeAreaEmphasis</code></td><td>T2</td><td>-0.048</td><td>-0.048</td><td>-2.02e-04</td></tr>
<tr><td>3</td><td><code>original_glrlm_LongRunHighGrayLevelEmphasis</code></td><td>DCE</td><td>-0.133</td><td>-0.133</td><td>-3.16e-04</td></tr>
<tr><td>4</td><td><code>original_firstorder_Kurtosis</code></td><td>T2</td><td>0.162</td><td>0.162</td><td>-8.86e-05</td></tr>
<tr><td>5</td><td><code>original_glcm_Imc1</code></td><td>ADC</td><td>0.289</td><td>0.289</td><td>4.20e-04</td></tr>
<tr><td>6</td><td><code>original_firstorder_Entropy</code></td><td>DCE</td><td>-0.071</td><td>-0.071</td><td>-1.15e-04</td></tr>
<tr><td>7</td><td><code>original_ngtdm_Coarseness</code></td><td>T1</td><td>-0.053</td><td>-0.053</td><td>4.75e-04</td></tr>
<tr><td>8</td><td><code>original_shape_Sphericity</code></td><td>T2</td><td>0.240</td><td>0.240</td><td>5.49e-06</td></tr>
<tr><td>9</td><td><code>original_glcm_Contrast</code></td><td>ADC</td><td>-0.305</td><td>-0.305</td><td>-3.81e-04</td></tr>
<tr><td>10</td><td><code>original_glszm_ZoneVariance</code></td><td>DCE</td><td>-0.530</td><td>-0.530</td><td>3.42e-05</td></tr>
<tr><td>11</td><td><code>original_glrlm_RunVariance</code></td><td>T2</td><td>0.138</td><td>0.138</td><td>-2.44e-04</td></tr>
<tr><td>12</td><td><code>original_firstorder_10Percentile</code></td><td>ADC</td><td>-0.235</td><td>-0.235</td><td>-3.02e-04</td></tr>
</table>

`compare.csv` holds the generated values at full precision. All 12 rows are shown.

## Supporting observations

`python checks.py` prints all of these.

1. **Sign structure.** Direction is "Higher risk" exactly when the coefficient is positive (12 of 12 rows). The LNM+ mean exceeds the LNM- mean exactly when the coefficient is positive, and the two group means have opposite signs in all 12 rows. The group difference ranges from 0.83 to 1.18 standard units and its correlation with the coefficient size is r = -0.19.
2. **Chance.** For one fixed seed and start position, the probability that 12 draws of N(0, 0.35) round to these 12 printed values is about 10^-36.6. This is not corrected for the number of seeds and offsets that a search covers.
3. **Figure 5 plots the same numbers.** The right panel of Figure 5 (page 8) is a raster image. Measuring its 12 bars against its axis ticks gives lengths equal to the 12 absolute coefficients, in descending order, each 0.0014-0.0019 short (one pixel is 0.0008; the offset is the same for every bar). The figure labels are in the same order as the table's coefficients sorted by absolute value.
4. **Table 3 is internally consistent.** For each of the 8 models there is exactly one integer confusion matrix (34 positive, 66 negative patients) consistent with the printed accuracy, sensitivity, specificity, PPV and NPV.
5. **Other recomputations.** Table 5's mean delta AUC values equal the differences of Table 3's AUCs except Deep fusion vs Radiomics (0.059 printed, 0.060 from Table 3). All 8 validation AUC point estimates in Table 3 end in 0 at the third decimal. Table 6's subgroups each add to n = 100 and 34 events.
6. **Table 1 P values.** Recomputed from the printed summaries, four of the eight agree to within 0.01 (age 0.69 vs 0.68; pelvic LNM 0.77 vs 0.78; FIGO stage 0.93 vs 0.94; reference standard 0.31 vs 0.31). The others differ by 0.03 to 0.10: HPV 0.69 (printed 0.72), squamous histology 0.74 (0.78), MRI suspicious nodes 0.76 (0.69), tumor size 0.67 (0.77). The printed P values may come from the unrounded data or other tests, so this is not a firm discrepancy.
7. **Cohort counts.** Table 1 gives 30 MRI-suspicious nodes in the validation cohort (28 in training), while Table 6 and the text give n = 28 for "MRI nodes positive" in the validation cohort.

## Not explained

- **Draws 0-11.** The 12 earlier draws of the stream do not appear in any table of the paper. Whether a program used them for something else (for example a different set of 12 coefficients) is unknown.
- **Other columns of Table 2.** ICC, LNM- and LNM+ (mean +/- SD) are not reproduced by any generator in the screen (Tables 2-7 were screened as CSV, `screen/screen_summary.txt`, against the main generator index, on CPU with the ordered, sorted and trend matchers; the screen found only the Std. coeff. column). With 12 values per column, a screen can detect only exact-precision matches. A search of seed 11's first 600 normal and uniform draws for linear relations with the sign-adjusted LNM/ICC columns found none.
- **Raster dots in Figure 5 (left).** The rad-score points are an embedded raster image, and the plotted points were not extracted or screened.
- **Table 2 title.** The title says "summary statistics in the validation cohort", while the Methods say the signature was derived in the training cohort. The paper does not state in which cohort the "Std. coeff." values were computed.
- **How the values entered the paper** is not established by this repository.

## Open checks

- Ask the authors for the fitted LASSO model (coefficients and scaling) and the signature-score formula used for Figure 5.
- Extract the Figure 5 rad-score dots and screen them.
- Check whether the group means and SDs in Table 2 can be reproduced from patient-level features, which are not public.

## Technical notes

- `np.random.default_rng(11)` is NumPy's current `Generator` (PCG64 bit generator) and draws normals with the ziggurat method, one stream value per draw. The remark on the polar method and pairs in the Generator details below describes NumPy's legacy `RandomState` and does not apply to this finding.
- "Stream positions 12-23" are 0-based: 12 draws are consumed, then the next 12 are scaled by 0.35.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF table screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13696493.1/PMC13696493.1.pdf [page 6], column 'p6 col@x347 y111' | `rng = np.random.default_rng(11)`, then `rng.normal(0, 0.35, 24)` | — | 12–23 | 12 of 12 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Frontiers-in-Medicine-2026-PMC13696493-10.3389--fmed.2026.1910248-radiomics-signature-coefficients.csv` | Table 2 transcribed from the article, with the paper's column names |
| `replay.py` | regenerates the 12 coefficients with NumPy and compares each cell; writes `compare.csv` |
| `compare.csv` | published, generated and difference for each coefficient |
| `checks.py` | consistency checks that need no generator |
| `requirements.txt` | `numpy`, `scipy`, `pymupdf` |
| `screen/` | the Table 2-7 column files that were screened, and the screen's summary |
| `sources/` | local copy of the article PDF and XML (not committed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "The author(s) declared that financial support was received for this work and/or its publication. This work was supported by the Hubei Provincial Natural Science Foundation of China (Grant No. 2026AFC0395)."

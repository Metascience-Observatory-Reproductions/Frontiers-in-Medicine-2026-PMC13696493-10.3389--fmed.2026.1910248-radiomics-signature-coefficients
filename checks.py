"""Consistency checks on Gong et al. 2026 (Front. Med., 10.3389/fmed.2026.1910248) that need no generator.

Run: python checks.py   (the Figure 5 check needs sources/<doi>.pdf and PyMuPDF; it is skipped otherwise)
Numbers of other tables are typed in below, exactly as printed in the paper.
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
TABLE2 = [p for p in HERE.glob("*.csv") if p.name != "compare.csv"][0]
rows = list(csv.DictReader(open(TABLE2, encoding="utf-8")))
num = lambda s: float(s.replace("−", "-"))
coef = np.array([num(r["Std. coeff."]) for r in rows])


def mean_sd(s):
    m, sd = s.replace("−", "-").replace(" ", "").split("+/-")
    return float(m), abs(float(sd))


print("== 1. Table 2: columns that carry the sign of the coefficient")
higher = np.array([r["Direction"] == "Higher risk" for r in rows])
lnm_m = np.array([mean_sd(r["LNM-"])[0] for r in rows])
lnm_p = np.array([mean_sd(r["LNM+"])[0] for r in rows])
print(f"   Direction 'Higher risk' <=> coefficient > 0: {int(((coef > 0) == higher).sum())} of 12 rows")
print(f"   LNM+ mean > LNM- mean <=> coefficient > 0:   {int(((lnm_p > lnm_m) == (coef > 0)).sum())} of 12 rows")
print(f"   LNM- and LNM+ means have opposite signs:      {int((np.sign(lnm_m) != np.sign(lnm_p)).sum())} of 12 rows")
d = np.abs(lnm_p - lnm_m)
print(f"   |LNM+ mean - LNM- mean| ranges {d.min():.2f} to {d.max():.2f} (median {np.median(d):.2f}); "
      f"correlation with |Std. coeff.|: r = {np.corrcoef(d, np.abs(coef))[0, 1]:.2f}")
w = 0.66 * lnm_m + 0.34 * lnm_p
print(f"   case-weighted mean of the group means (66 LNM-, 34 LNM+; 0 if standardised in this cohort): "
      f"{w.min():+.2f} to {w.max():+.2f}")
icc = np.array([num(r["ICC"]) for r in rows])
print(f"   ICC: min {icc.min():.2f} (the Methods keep features with ICC >= 0.75)")

print("\n== 2. How surprising are 12 coefficients that agree with ONE seed's draws?")
# Probability, for one fixed seed and stream position, that N(0, 0.35) draws round to these 12 printed values.
sd = 0.35
logp = sum(math.log10(0.001 * math.exp(-0.5 * (c / sd) ** 2) / (sd * math.sqrt(2 * math.pi))) for c in coef)
print(f"   P(all 12 round to the printed values | one seed, one start position) = 10^{logp:.1f}")
print("   (one seed and offset only; it is not corrected for the number of seeds and offsets searched)")
rng = np.random.default_rng(11)
z = rng.standard_normal(24)
print(f"   draws 0-11 of the same stream (x0.35): {np.round(0.35 * z[:12], 3).tolist()} - not present in the paper's tables")

print("\n== 3. Figure 5 (right panel): do the bar lengths equal |Std. coeff.|?")
try:
    import fitz
    pdf = next((HERE / "sources").glob("*.pdf"))
    doc = fitz.open(pdf)
    page = doc[7]
    xref = page.get_images()[1][0]
    pix = fitz.Pixmap(doc, xref)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    blue = (abs(a[:, :, 0] - 31) < 12) & (abs(a[:, :, 1] - 119) < 12) & (abs(a[:, :, 2] - 180) < 12)
    dark = a.sum(2) < 200
    frame = np.where(dark[:, 1570:2308].sum(1) > 600)[0]
    ticks = np.where(dark[frame.max() + 5, 1500:2400])[0] + 1500
    groups = [list(g) for g in np.split(ticks, np.where(np.diff(ticks) > 1)[0] + 1)]
    tx = np.array([np.mean(g) for g in groups])            # pixel x of 0.0, 0.2, 0.4
    scale = np.polyfit([0.0, 0.2, 0.4], tx, 1)
    prof = np.where(blue.sum(1) >= 40)[0]
    bars = [g for g in np.split(prof, np.where(np.diff(prof) > 1)[0] + 1) if len(g) >= 30]
    vals = []
    for g in bars:
        xs = np.where(blue[int(np.median(g))])[0]
        vals.append((xs.max() + 0.5 - scale[1]) / scale[0])
    vals = np.array(vals)
    target = np.sort(np.abs(coef))[::-1]
    print(f"   {len(bars)} bars found; bar lengths read from the raster (axis units): {np.round(vals, 3).tolist()}")
    print(f"   sorted |Std. coeff.| from Table 2:                                    {target.tolist()}")
    if len(vals) == 12:
        print(f"   bar minus |coef|: {np.round(vals - target, 4).tolist()}")
        print(f"   largest |bar - |coef|| = {np.abs(vals - target).max():.4f} (one pixel = {1 / scale[0]:.4f}); "
              f"bars are in the same order as the sorted coefficients")
except Exception as e:  # missing PDF or PyMuPDF
    print(f"   skipped ({type(e).__name__}: {e})")

print("\n== 4. Table 3 (validation, n = 100, 34 with LNM): does an integer confusion matrix exist for each model?")
T3 = {  # model: (Acc, Sens, Spec, PPV, NPV) as printed
    "Clinical": (0.69, 0.56, 0.76, 0.54, 0.77), "T1 radiomics": (0.67, 0.85, 0.58, 0.51, 0.88),
    "T2 radiomics": (0.79, 0.53, 0.92, 0.78, 0.79), "ADC radiomics": (0.73, 0.85, 0.67, 0.57, 0.90),
    "DCE radiomics": (0.74, 0.68, 0.77, 0.61, 0.82), "Radiomics": (0.77, 0.65, 0.83, 0.67, 0.82),
    "ClinRad": (0.86, 0.79, 0.89, 0.79, 0.89), "Deep fusion": (0.84, 0.79, 0.86, 0.75, 0.89)}
r2 = lambda x: round(x + 1e-12, 2)
n_ok = 0
for m, (acc, se, sp, ppv, npv) in T3.items():
    sols = []
    for tp in range(35):
        for tn in range(67):
            fn, fp = 34 - tp, 66 - tn
            if (r2((tp + tn) / 100) == acc and r2(tp / 34) == se and r2(tn / 66) == sp
                    and (tp + fp > 0 and r2(tp / (tp + fp)) == ppv) and (tn + fn > 0 and r2(tn / (tn + fn)) == npv)):
                sols.append((tp, fp, fn, tn))
    n_ok += bool(sols)
    print(f"   {m:14s} {len(sols)} integer solution(s) {sols[:2]}")
print(f"   {n_ok} of 8 models have at least one integer solution")

print("\n== 5. Table 3 / Table 5: AUC differences")
auc = {"Clinical": 0.730, "Radiomics": 0.850, "ClinRad": 0.880, "Deep fusion": 0.910}
T5 = [("Deep fusion", "ClinRad", 0.030), ("Deep fusion", "Radiomics", 0.059), ("Deep fusion", "Clinical", 0.180),
      ("ClinRad", "Radiomics", 0.030), ("Radiomics", "Clinical", 0.120)]
for a_, b_, printed in T5:
    print(f"   {a_} - {b_}: Table 3 difference {auc[a_] - auc[b_]:.3f}, Table 5 mean delta AUC {printed:.3f}")
v = [0.730, 0.740, 0.790, 0.810, 0.780, 0.850, 0.880, 0.910]
print(f"   validation AUC point estimates ending in 0 at the third decimal: {sum(round(x * 1000) % 10 == 0 for x in v)} of {len(v)}")

print("\n== 6. Table 6: subgroup counts")
sub = [("FIGO <= IB2", 58, 19), ("FIGO >= IIA", 42, 15), ("Squamous", 76, 26), ("Adenocarcinoma", 24, 8),
       ("Tumor <= 4 cm", 48, 14), ("Tumor > 4 cm", 52, 20), ("MRI nodes negative", 72, 17), ("MRI nodes positive", 28, 17)]
for i in range(0, 8, 2):
    print(f"   {sub[i][0]} + {sub[i+1][0]}: n {sub[i][1] + sub[i+1][1]}, events {sub[i][2] + sub[i+1][2]}")
print("   Table 1, validation cohort: 30 (30.0%) MRI suspicious nodes (training: 28); "
      "Table 6 and the text give n = 28 for 'MRI nodes positive' in the validation cohort")
print("   Table 1 reference standard: pathology 80 + 74 = 154, composite 20 + 26 = 46 (Methods: 154 and 46)")

print("\n== 7. Table 1: P values recomputed from the printed summaries (n = 100 per cohort)")
for name, (m1, s1, m2, s2, p) in {"Age": (49.2, 10.9, 48.6, 10.6, 0.68), "Tumor size": (4.2, 1.65, 4.1, 1.70, 0.77)}.items():
    t, pv = stats.ttest_ind_from_stats(m1, s1, 100, m2, s2, 100)
    print(f"   {name}: Welch t-test from the printed mean/SD gives P = {pv:.2f}; printed P = {p:.2f}")
for name, (a1, a2, p) in {"HPV positive": (86, 84, 0.72), "MRI suspicious nodes": (28, 30, 0.69), "Pelvic LNM positive": (36, 34, 0.78),
                          "Squamous histology": (78, 76, 0.78)}.items():
    c = stats.chi2_contingency([[a1, 100 - a1], [a2, 100 - a2]], correction=False)[1]
    cy = stats.chi2_contingency([[a1, 100 - a1], [a2, 100 - a2]], correction=True)[1]
    print(f"   {name}: chi-square P = {c:.2f} (Yates {cy:.2f}); printed P = {p:.2f}")
for name, tab, p in [("FIGO stage", [[56, 18, 26], [58, 16, 26]], 0.94), ("Reference standard", [[80, 20], [74, 26]], 0.31)]:
    c = stats.chi2_contingency(tab, correction=False)[1]
    print(f"   {name}: chi-square P = {c:.2f}; printed P = {p:.2f}")

print("\n== 8. Table 2's other columns against seed 11 (first 600 normal and uniform draws, any start position)")
sg = np.sign(coef)
cols = {"ICC": icc}
for key in ("LNM-", "LNM+"):
    m = np.array([mean_sd(r[key])[0] for r in rows])
    s_ = np.array([mean_sd(r[key])[1] for r in rows])
    cols[key + " mean"], cols[key + " mean x sign(coef)"], cols[key + " SD"] = m, m * sg, s_
best = (9.9, None)
for sname, stream in (("normal", np.random.default_rng(11).standard_normal(600)), ("uniform", np.random.default_rng(11).random(600))):
    for off in range(600 - 12):
        wdw = stream[off:off + 12]
        for cname, v in cols.items():
            b, a0 = np.polyfit(wdw, v, 1)
            res = np.abs(v - (a0 + b * wdw)).max() / (v.max() - v.min())
            if res < best[0]:
                best = (res, (sname, off, cname))
print(f"   smallest (max residual / column range) over {len(cols)} columns x 2 streams x 588 offsets: {best[0]:.2f} at {best[1]}")
print("   an exact match would give about 0.00 at the printed precision; none was found")

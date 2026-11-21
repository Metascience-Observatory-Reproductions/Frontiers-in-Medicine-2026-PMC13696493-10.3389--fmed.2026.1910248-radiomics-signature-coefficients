"""Regenerate the 'Std. coeff.' column of Table 2 (Gong et al. 2026, Front. Med.) with NumPy only.

Recipe: rng = np.random.default_rng(11); draw 24 standard normals; the 12 coefficients are
0.35 * (draws 13-24), i.e. stream positions 12-23 counted from 0. The first 12 draws are
consumed and are not used by any printed value.

Writes compare.csv (published, generated, diff) and exits non-zero unless every printed
coefficient equals the generated value rounded to the printed three decimals.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = [p for p in HERE.glob("*.csv") if p.name != "compare.csv"][0]

rows = list(csv.DictReader(open(TABLE, encoding="utf-8")))

rng = np.random.default_rng(11)
z = rng.standard_normal(24)
generated = 0.0 + 0.35 * z[12:24]

out, n_ok = [], 0
for i, (r, g) in enumerate(zip(rows, generated)):
    text = r["Std. coeff."]                       # as printed, with a Unicode minus
    published = float(text.replace("−", "-"))
    printed_from_generated = f"{g:.3f}"
    ok = printed_from_generated == f"{published:.3f}"
    n_ok += ok
    d = published - g
    out.append({"row": i + 1, "Feature": r["Feature"],
                "Std. coeff._published": text.replace("−", "-"),
                "Std. coeff._generated": repr(float(g)),
                "Std. coeff._diff": "0" if d == 0 else f"{d:.2e}"})

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"Table 2, 'Std. coeff.': {n_ok} of {len(rows)} cells reproduced "
      f"(numpy default_rng(11), standard_normal, draws 12-23, 0.35 * z)")
print(f"max |published - generated| = {max(abs(float(o['Std. coeff._diff'])) for o in out):.2e} (half the printed step is 5.00e-04)")
print(f"\n{n_ok} of {len(rows)} cells reproduced.")
sys.exit(0 if n_ok == len(rows) else 1)

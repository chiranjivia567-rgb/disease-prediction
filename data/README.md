# Data

The raw files in `raw/` are committed so the project trains offline and
reproducibly. Re-create them from their official sources with
`disease-prediction download` — every download is verified against a SHA-256
checksum, so a silently changed upstream file is caught rather than trained on.

| File | Patients | Source | Licence |
|---|---|---|---|
| `raw/heart_disease.csv` | 303 | [UCI Heart Disease — Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease) (`processed.cleveland.data`) | CC BY 4.0 |
| `raw/diabetes.csv` | 768 | [Pima Indians Diabetes — OpenML #37](https://www.openml.org/d/37) (originally UCI) | Public |
| *(bundled with scikit-learn)* | 569 | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | CC BY 4.0 |

## What was changed from the originals

Only renaming and label encoding — no rows are dropped and no values imputed on disk:

- **Heart disease:** columns renamed to readable names (`thalach` → `max_heart_rate`, …);
  `?` markers become empty cells; the 0–4 severity label `num` becomes a binary
  `target` (1 = any disease).
- **Diabetes:** columns renamed (`plas` → `glucose`, …); `tested_positive` → `target = 1`.
  Impossible zeros (glucose, blood pressure, skin thickness, insulin, BMI) are kept in
  the CSV and converted to missing values when loaded.
- **Breast cancer:** loaded from scikit-learn; the label is flipped so that
  `target = 1` means **malignant** (the disease we predict).

## Citations

- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Symposium on Computer Applications in Medical Care*, 261–265.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

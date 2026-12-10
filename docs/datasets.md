---
icon: simple/markdown
---

# Datasets

Data is loaded in code and not stored in this repository.
See `src/ds_foundations/data.py`.

## Heart Disease (Cleveland)

Used for: classification, model evaluation, trees and ensembles.

- **Rows:** 303 patients
- **Target:** `disease`, presence of heart disease (derived from `num` > 0)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Source:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
  *Heart Disease* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C52P4X>

| Variable | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (1–4) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG result (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels coloured by fluoroscopy (has missing values) |
| `thal` | Thalassemia test result (has missing values) |

```python
from ds_foundations.data import load_heart
df = load_heart()
```
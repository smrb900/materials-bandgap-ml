# Data-driven screening of 2D semiconductor band gaps

A small materials-informatics project using the public JARVIS-DFT dataset to investigate whether chemically and structurally similar 2D materials have similar calculated band gaps.

This is a new, standalone implementation inspired by an earlier individual materials-data-science project. It uses a transparent nearest-neighbor regression model rather than copying the original course notebook.

## Data and method

Download the 2022 2D JSON ZIP archive from [JARVIS-DFT v8](https://doi.org/10.6084/m9.figshare.6815705.v8) ([archive link](https://ndownloader.figshare.com/files/38521268)). Dataset attribution: Kamal Choudhary, JARVIS-DFT 2D dataset, Figshare (2022), CC BY 4.0 as documented by its repository. The data itself is not bundled.

The script derives a reduced-composition group from atomic species, constructs features using elemental fractions and cell geometry, standardizes descriptors using training statistics only, and compares a nearest-neighbor regressor with a median predictor. It uses a held-out composition split: polymorphs with the same reduced formula cannot appear on both sides.

## Run

Python 3.10+; no third-party Python packages required.

```bash
python evaluate.py /path/to/d2-12-12-2022.json.zip
python -m unittest discover -s tests
```

The target is the reported `optb88vdw_bandgap` (eV). Output includes structure/formula counts, MAE, RMSE, and the median baseline.

## Local evaluation

On the 2022 archive, the fixed composition split produced 889 training structures and 214 test structures, with 879 unique formulas across all 1,103 valid structures and no overlapping formulas between training and test.

| Model | Held-out MAE (eV) | Held-out RMSE (eV) |
| --- | ---: | ---: |
| Median baseline | 0.945 | 1.189 |
| 5-neighbor regression | 0.728 | 0.994 |

These are results of this standalone implementation, not copied course-project results.

## Scope and limitations

This is an illustrative materials screening baseline, not a transistor qualification tool or experimental band-gap prediction. It omits defect effects, electronic structure details, and leakage mechanisms. Formula-held-out testing does not guarantee generalization to entirely unseen chemical families. Further work includes comparing regularized regression and tree-based models, grouped cross-validation, and uncertainty estimates.

Author: Samir Bayramzada.

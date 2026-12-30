# Routine laboratory biomarkers and their correlations in stage III versus stage I/II MRONJ: analysis code

This repository contains the code that reproduces the analyses of the associated manuscript (Yu Zhang, Shike Liu, and Houwei Zhu; in preparation) from a public, de-identified dataset of 286 surgically treated patients with medication-related osteonecrosis of the jaw (MRONJ).

## Contents

| Folder or file | Content |
|---|---|
| `code/` | Analysis code: data preparation, differential correlation analysis, discrimination analyses, plotting functions |
| `scripts/` | Pipeline (`run_all.py`) and the additional analyses: clinical extension, probability curves, single-operation subset, Table 1 characteristics, supplementary and follow-up analyses, record-level checks, review checks, and permutation calibration (`review_checks/`) |
| `data/` | The public dataset, redistributed unchanged under CC BY 4.0 (see `data/DATA_SOURCE.md`) |
| `reference/` | Reference results: the original analysis outputs (`uploaded_results/`) and the outputs of the additional analyses (`internal_results/`); the pipeline compares every rerun result with these files |
| `requirements.txt`, `requirements-ml.txt` | Pinned package versions |
| `run_windows.bat`, `run_mac_linux.sh` | One-step runners |

## Requirements

Python 3.11. The discrimination analyses additionally need XGBoost, TabPFN, and PyTorch; without them, the pipeline uses the original discrimination results and reruns everything else.

## Running

Use a short folder path on Windows (for example `C:\MRONJ`); PyTorch contains files whose full paths exceed the Windows limit of 260 characters in deep folders.

Windows:
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
run_windows.bat
```

macOS or Linux:
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-ml.txt
.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
bash run_mac_linux.sh
```

The complete run takes about 20 minutes. The pipeline checks the SHA256 of the dataset, runs each step, and writes:

- `run_output/results/`: all analysis results (JSON);
- `run_output/build/`: Fig. 1 and Fig. 2 (PDF, EPS, TIFF);
- `run_output/run_report.json`: the comparison of every result file with `reference/` and an overall verdict.

On a second computing platform (Windows 11, Python 3.11), all result files were identical or numerically equivalent (relative difference ≤ 1e-6) to the reference files, except for the TabPFN classifier, whose pooled AUROC differed by at most 0.004 (verdict `TabPFN-ONLY DIFFERENCES`, exit code 3).

## Permutation calibration

The permutation calibration of the differential correlation analysis (1,000 permutations, about 35–50 minutes) runs separately. In the activated environment:

```
python scripts/review_checks/perm_calibration.py --code-dir code --file "data/De-identified clinical and laboratory dataset of surgically treated MRONJ patients.xlsx" --outdir run_output/perm --observed --chunks 0 12
python scripts/review_checks/stepdown.py --indir run_output/perm --output run_output/perm/calibration.json --reference reference/internal_results/review_checks_20261224/calibration_D64_full.json
```

The last line of the output reads `comparison with reference: IDENTICAL` when the calibration is reproduced.

## License

Code: MIT License (see `LICENSE`). Data: CC BY 4.0, Li K (2026), Mendeley Data, https://doi.org/10.17632/f6yxfvkr4c.1.

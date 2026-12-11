# Behaviour features for detecting unseen network attacks

Code for the study of the same name. We ask whether 45 features that describe what a host did
recently help a small model detect attack types that were **absent from training**.

The model raises an alert if any of four parts says so: a multi-class LightGBM, a two-class
LightGBM score, an Isolation Forest on the behaviour features, and a small neural network on the
flow's own columns. Addresses, ports and times are used only to count; they are never model inputs.

## Main result

Mean detection of the hidden attack type at a 1% false-alarm target (measured false alarms in
brackets).

| Method | CIC-IDS2017 random | CIC-IDS2017 time | CIDDS-001 random | CIDDS-001 time |
|---|---|---|---|---|
| Random Forest, flow columns | 76.2 (1.00) | 69.6 (1.52) | 26.1 (1.03) | 35.1 (1.58) |
| Random Forest + behaviour features | 83.8 (1.09) | 87.6 (3.24) | 89.8 (1.00) | 98.7 (1.45) |
| Full model | 91.9 (0.94) | 79.0 (1.96) | 90.6 (0.80) | 99.0 (1.25) |

Most of the gain on new data comes from the features, not from the model design. Unseen botnet
traffic stays hard: the plain Random Forest detects far more of it.

## Files

| File | What it does | Paper |
|---|---|---|
| `zaro.py` | Hide one attack type at a time on CIC-IDS2017 | Tables 3, 4, 5 |
| `confusion.py` | Confusion matrices (training and test) for the full model | Figures 2, 3 |
| `cidds.py` | The same test on CIDDS-001 | Table 6 |
| `f1_scores.py` | F1 scores from the two CSV files above | Tables 7, 8 |
| `compare.py` | Time-block comparison and what each part adds | Tables 9, 10 |
| `botfix.py` | The run that added the neural network | Section 5.4 |
| `cross2.py`, `cross_test.py` | Train on 2017, test on 2018 | Table 11 |
| `hybrid_ids.py`, `improve.py`, `tune.py` | Shared code: loading, features, splits, models | |
| `cidds_look.py` | First look at the CIDDS-001 files | |
| `detector.py` | Scan your own flow files (see `USE.md`) | |

## Data

The data is not included. Download it from its authors and follow their terms.

- Corrected CIC-IDS2017 and CSE-CIC-IDS2018:
  https://intrusion-detection.distrinet-research.be/CNS2022/
- CIDDS-001: https://www.hs-coburg.de/cidds

## Running

```
pip install -r requirements.txt
python zaro.py --data cic2017
python f1_scores.py zaro.csv --data 2017
python cidds.py --data cidds001
python f1_scores.py cidds.csv --data cidds
python compare.py --data cic2017
python botfix.py --data cic2017
python cross2.py --train cic2017 --zip cse-cic-ids2018.zip
```

- Each experiment script accepts `--smoke` for a quick code check on a small part.
- The full runs need a lot of memory and time. We ran them on Kaggle.
- `cross2.py` needs the `unzip` command (present on Linux and Kaggle).
- Results change a little between machines and package versions.

## Credit

`zaro.py` follows the protocol of A. Zaro (arXiv 2611.00713), whose code is at
https://github.com/abdulhamid-zaro/robustness-vs-zeroday-nids (MIT licence). It was re-written
from reading that code.

## Responsible use

`detector.py` only writes a list of alerts. Use it only on networks you own or have written
permission to monitor. It was built and tested on laboratory data and does not replace a firewall,
antivirus or rule-based intrusion detection.

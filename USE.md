# How to check your own traffic

`detector.py` **only writes a list of alerts**. It does not block anything.
Use it only on networks you own or have written permission to monitor. Traffic files contain private data.

It uses the model **without** the neural network.

## What you need

1. These files in one folder: `detector.py`, `hybrid_ids.py`, `improve.py`, `tune.py`, `requirements_detector.txt`.
2. Python packages:

```
pip install -r requirements_detector.txt
```

3. Your traffic as **flow CSV files** made by the same tool as the training data:
   the fixed CICFlowMeter, https://github.com/GintsEngelen/CICFlowMeter
   - A capture file (pcap) is not enough by itself. This tool turns it into a CSV.
   - Its page documents running it with Docker. We have not tested it.
   - Other flow tools give different columns or different values. Do not use them.

## Step 1: train the model

No trained model is included. You need the corrected CIC-IDS2017 CSV files (the folder `cic2017`).
Training uses a lot of memory and takes a long time; Kaggle is easier.

```
python detector.py train --data cic2017 --model model.joblib
```

**Important:** the new file holds alarm limits from **lab** traffic. Do step 2 before any scan;
the script will not remind you.

## Step 2: set the alarm limits on your normal traffic

Collect flows from a period you believe has **no attack**. At least 10,000 flows; more is better,
and several days at different hours is best.

```
python detector.py calibrate --data my_normal --model model.joblib
```

- The default limit is 0.5% false alarms. For fewer alarms add `--budget 0.001` (use 100,000 flows or more).
- If you see a WARNING, the model does not fit your network well, or the "normal" traffic is not clean.
- Do this again when your network changes.

## Step 3: scan new traffic

```
python detector.py scan --data my_new_traffic --model model.joblib --out alerts.csv
```

Use one continuous period at a time. The model counts earlier connections, so very small files lose information.

## Reading `alerts.csv`

| Column | Meaning |
|---|---|
| verdict | `Known attack`: the model recognised a type. `Suspicious`: unusual, no type |
| attack_name | The type, if known. It can be wrong |
| why | Which check raised it: `name`, `attack-score`, `unusual-behaviour` |
| attack_score, unusual_score | Higher is more unusual. Use them to sort |

An alert is **something to look at**, not proof. No alert does **not** mean you are safe.

## What was tested

One full run on Kaggle (train, calibrate on Monday, scan Friday) finished without errors.
It is a **code check**, not an accuracy result: the model had trained on those days.

- Unseen time blocks, all types learned: 100% of Bot, Brute Force, DDoS, DoS, PortScan, WebAttack
  (12 flows) and Heartbleed (11 flows) raised an alert; Infiltration 81% (36 flows). False alarms 0.48%.
- Limits set on Monday gave 0.41% alerts on Monday, but **1.1%** on Friday's normal flows.
  So real false alarms can be 2 to 3 times your limit, or more.
- It was not run on Windows or on traffic from outside this dataset.

## Limits

- Trained on lab data from 2017. Expect weaker results on your network.
- A new kind of bot is not detected. Slow attacks may be missed.
- It reads saved files. It is not a live, real-time system.
- Open only model files you made yourself. Loading a model file can run code.
- Test it first: run your own authorised port scan on your own test machine and check that it shows up.
- Keep your normal security tools (firewall, antivirus, a rule-based IDS). This does not replace them.

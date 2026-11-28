# Data

**Dataset:** Credit Card Fraud Detection: European cardholders, September 2013, collected and anonymised by Worldline together with the Machine Learning Group of Université Libre de Bruxelles (ULB).

| Property | Value |
|---|---|
| Canonical source | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Public mirror (no login) | https://zenodo.org/records/7395559 (publishes the MD5) |
| File | `creditcard.csv`, 150.8 MB |
| MD5 | `e90efcb83d69faf99fcab8b0255024de` |
| Rows | 284,807 transactions over 48 hours |
| Fraud | 492 (0.1727 %) |
| Columns | `Time` (seconds since first transaction), `V1`…`V28` (PCA components), `Amount` (EUR), `Class` (1 = fraud) |
| Licence | Open Database License (ODbL) |

The CSV is **not committed** to this repository because of its size and licence. To fetch and verify it, run:

```bash
python data/download_data.py
```

The script tries three public mirrors that need no credentials (Zenodo, the TensorFlow tutorial bucket, and a university course repository on GitHub that contains the original Kaggle file). It then checks the MD5 and the row and fraud counts. If none of the mirrors is reachable, download `creditcard.csv` from Kaggle into this folder and rerun the script, which will just verify the file.

`python -m src.data_pipeline` then writes the chronological splits to `data/splits/{train,val,test}.csv`. These files are git-ignored and regenerated deterministically.

**Citation:** A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," *IEEE SSCI*, 2015.

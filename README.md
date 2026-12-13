# Viral Genome Multi-Class Classification (NLP + Streamlit)

Semester project: **NLP Multiclass Text Classification and Deployment.**
A genome sequence is treated as *text*: overlapping **6-mers** are the "words", **TF-IDF** turns each sequence into a vector, and classical ML models predict one of **6 classes**:
SARS-CoV-1, MERS, SARS-CoV-2, Ebola, Dengue, Influenza.

* **Live app:** `<ADD YOUR STREAMLIT URL HERE AFTER DEPLOYING>` (see `docs/DEPLOYMENT_GUIDE.md`)
* **GitHub repo:** `<ADD YOUR REPO URL HERE>`
* **Dataset source link:** `<ADD THE LINK WHERE YOU DOWNLOADED THE DATA>`. The `PID` column holds NCBI GenBank-style accession IDs (e.g. `AB257344`). Your teacher requires this link, so add it before submitting.

## Dataset
| Item | Value |
|---|---|
| Files | `Trainingdata.xlsx` (1,500 rows), `Testdata-1.xlsx` (3,143), `Testdata-2.xlsx` (1,090) in `dataset/raw/` |
| Input text column | `SEQ` (nucleotide sequence) |
| Target column | `CLASS` (1-6) / `CLASSNAME` |
| Classes | 6 (multi-class) |
| Cleaned working dataset | `dataset/cleaned_dataset.csv`: **1,395 unique sequences**, columns `text`, `label` (105 duplicates removed from 1,500) |
| Missing values / duplicates after cleaning | 0 / 0 |

**About "10,000 instances":** the three files together contain only **4,799 unique valid sequences**, so a genuine 10,000-record dataset does not exist. Nothing was duplicated or synthesised to reach 10,000; the working dataset is the full cleaned Training file. Test files were cleaned, and every sequence also present in the Training file was removed from them to avoid leakage (Testdata-1: 2,624 left; Testdata-2: 996 left).

## Pipeline
1. Clean: upper-case, remove FASTA headers/whitespace/gaps/digits, `U`->`T`, ambiguity codes -> `N` (`preprocessing.py`, shared by training and the app).
2. Tokenize into overlapping **6-mers**; k chosen from {4, 6, 8} by 3-fold CV on training data only.
3. **TF-IDF** (`sublinear_tf`, `min_df=2`, `max_df=0.95`, `max_features=20000`) fitted on training data only.
4. 80/20 stratified split (`random_state=42`): 1,116 train / 279 test.
5. Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM (calibrated), Decision Tree.
6. Metrics: accuracy, precision, recall, F1 (macro + weighted), confusion matrices.

## Results (20% hold-out, n = 279)
| Model | Accuracy | Macro F1 | Weighted F1 | Worst-class F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9928 | 0.9928 | 0.9928 | 0.988 |
| **Logistic Regression (selected)** | **1.0000** | **1.0000** | **1.0000** | **1.000** |
| SVM (Linear, calibrated) | 1.0000 | 1.0000 | 1.0000 | 1.000 |
| Decision Tree | 0.9964 | 0.9962 | 0.9964 | 0.988 |

On the unseen external files (3,404 unique sequences, heavily imbalanced) Logistic Regression and SVM scored 100%, Naive Bayes 99.68% accuracy and the Decision Tree 99.32%.
Logistic Regression and SVM tied; Logistic Regression was chosen because it is equally accurate, ~12x faster to train, and gives native probabilities (the SVM needs a calibration wrapper).

**Honest caveats:** perfect scores mean this task is easy for k-mer features; the files also contain many closely related strains, so near-identical sequences can appear in both train and test. The app is **unreliable for very short fragments** (under ~1,000 bases) and cannot recognise viruses outside the six classes.

## Repository layout
```
app.py                    Streamlit app
preprocessing.py          shared cleaning function
model.pkl                 trained Logistic Regression
vectorizer.pkl            fitted TF-IDF vectorizer
model_info.json           metadata shown in the app
sample_sequences.json     example inputs for the app buttons
requirements.txt
dataset/cleaned_dataset.csv, dataset/raw/*.xlsx
notebooks/NLP_Project.ipynb   full workflow (already executed)
evaluation/               classification_report.txt, model_comparison.csv, external_test_results.csv, confusion_matrix.png
images/                   EDA and evaluation plots
presentation/final_presentation.pptx
docs/                     DEPLOYMENT_GUIDE.md, VIVA_PREPARATION.md
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To retrain: open `notebooks/NLP_Project.ipynb` and run all cells (needs `jupyter`, `seaborn`, `openpyxl`); it regenerates the pickles, plots and metrics.

Python 3.12 or 3.13 is recommended. `scikit-learn` is pinned to the version the pickles were created with.

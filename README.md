# Student Essay Plagiarism Detection Using NLP and Machine Learning

An undergraduate B.Tech Machine Learning laboratory project implementing an end-to-end plagiarism detection pipeline over the **PAN Plagiarism Corpus 2011 (`PAN-PC-11`)** using modular Python packages (`src/`), persistent indexes/models (`indexes/`, `models/`), automated unit/integration tests (`tests/`), and six executable Jupyter Notebooks (`notebooks/`).

---

## 1. Problem Statement
Detect verbatim copying, lightly modified text, obfuscated borrowing, and semantic paraphrasing in student essays against reference documents by combining lexical overlap/edit metrics, sparse word and character TF-IDF cosines, dense transformer sentence embeddings (`all-MiniLM-L6-v2`), supervised Machine Learning classifiers, and two-stage corpus retrieval + passage highlighting.

## 2. Project Objectives
1. Recursively discover, audit, and parse `PAN-PC-11` `.txt` documents and `.xml` plagiarism annotations across split `part1/` + `part2/` directories while preserving exact raw character offsets.
2. Build leakage-safe `train` / `val` / `test` splits grouped by document-relationship connected components (`0` shared suspicious documents, source documents, duplicate groups, or passage texts across splits) alongside unrelated and topic-matched hard negatives.
3. Engineer **9 similarity features** (8 lexical/TF-IDF metrics + 1 chunked MiniLM semantic cosine) with sparse `train`-only TF-IDF fitting and incremental `.npz` disk embedding caching.
4. Train, tune via 3-fold `StratifiedGroupKFold`, and compare a **Cosine Threshold Baseline** against **Logistic Regression**, **Random Forest**, and **SVM** across **Lexical-only**, **Semantic-only**, and **Combined** feature ablation studies.
5. Evaluate pair classification, standalone corpus retrieval (`Recall@K`), and character-level passage localization separately on untouched `PAN-PC-11` test data.
6. Provide a reusable zero-retraining detection engine (`PlagiarismDetector` + `SourceCorpusIndex`) supporting pairwise text comparison, TXT file comparison, and indexed corpus search with HTML `<mark>` highlighting and matched-text coverage.

---

## 3. Dataset Information (`PAN-PC-11`)
- **Corpus Source:** `PAN-PC-11` extracted under `data/raw/PAN-PC-11/` (`part1/` + `part2/`), containing `external-detection-corpus` (`source-document` + `suspicious-document`) and `intrinsic-detection-corpus`.
- **Full Corpus Audit (`notebooks/01_dataset_exploration.ipynb`, observed in `results/corpus_audit_summary.json`):**
  - Total discovered records: **`26,939`** (`0` XML parse errors, `0` duplicate-content documents)
  - `source-document/`: **`11,093`** total (`11,092` matched `.txt` + `.xml`, `1` `.xml`-only; languages: `en=10,420`, `de=471`, `es=202`)
  - `suspicious-document/`: **`15,846`** English documents (`11,093` external + `4,753` intrinsic)
  - Valid Annotations: **`61,063`** total (**`49,620`** external with `source_reference` + `11,443` intrinsic) across `artificial` (`49,801`), `translation` (`6,654`), and `simulated` (`4,608`) plagiarism.
- **Leakage-Safe Labeled Splits (`notebooks/02_data_preprocessing.ipynb`, `development` profile):**
  - Sampled from `1,000` external English suspicious documents (`max_pairs=2,500` positives before negative sampling across `649` connected components; `0` duplicates removed) -> **`6,251` total pairs**:
    - **`train` (`4,375`):** `1,750` positive, `1,750` `unrelated` negative, `875` `hard_negative` (`407` suspicious doc groups)
    - **`val` (`938`):** `375` positive, `375` `unrelated` negative, `188` `hard_negative` (`186` suspicious doc groups)
    - **`test` (`938`):** `375` positive, `375` `unrelated` negative, `188` `hard_negative` (`187` suspicious doc groups)
  - Leakage Verification (`verify_zero_split_leakage()`): **`passed = True`** (`0` suspicious-doc, source-doc, duplicate-group, or passage-text overlap across all split pairs).

---

## 4. System Architecture

```text
+-----------------------------------+
| data/raw/PAN-PC-11/               |
| part1 + part2 (26,939 TXT + XML)  |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+     +-----------------------------------+
| src/dataset.py                    |---->| data/processed/                   |
| Cross-dir discovery & XML parser  |     | corpus_*_audit.parquet + summary  |
+-----------------+-----------------+     +-----------------------------------+
                  |
                  v
+-----------------------------------+     +-----------------------------------+
| src/preprocessing.py              |---->| data/processed/                   |
| Clean, negatives, component split |     | {train,val,test,all}_pairs.parquet|
+-----------------+-----------------+     +-----------------------------------+
                  |
                  v
+-----------------------------------+     +-----------------------------------+
| src/features.py                   |---->| data/features/ & models/          |
| 8 Lexical + MiniLM Cosine (.npz)  |     | *_features.parquet, tfidf.joblib  |
+-----------------+-----------------+     +-----------------------------------+
                  |
                  v
+-----------------------------------+     +-----------------------------------+
| src/models.py                     |---->| models/                           |
| Group-CV tuning + Ablation study  |     | best_combined_model.joblib & meta |
+-----------------+-----------------+     +-----------------------------------+
                  |                                         |
                  v                                         v
+-----------------------------------+     +-----------------------------------+
| src/evaluation.py                 |     | src/detector.py & indexes/        |
| Untouched test metrics, ROC/PR,   |     | 10,419-doc sparse TF-IDF index +  |
| confusion matrices & error tables |     | Mode A/B/C engine + HTML marks    |
+-----------------+-----------------+     +-----------------------------------+
                  |                                         |
                  +--------------------+--------------------+
                                       |
                                       v
                  +-----------------------------------------+
                  | results/ & notebooks/06_plagiarism_      |
                  | detection_demo.ipynb (Zero-Retrain Demo)|
                  +-----------------------------------------+
```

---

## 5. Technology Stack
- **Language & Environment:** Python `3.11.0`, CPU-only execution (`15.64 GB` RAM laptop, `plagiascan` Jupyter kernel)
- **Data & Sparse Linear Algebra:** `numpy`, `pandas`, `scipy`, `pyarrow`
- **NLP & Embeddings:** `nltk`, `sentence-transformers` (`sentence-transformers/all-MiniLM-L6-v2`), `torch` (CPU), `rapidfuzz`, `defusedxml`
- **Machine Learning & Persistence:** `scikit-learn`, `joblib`, `pyyaml`, `tqdm`
- **Visualization & Notebooks:** `matplotlib`, `seaborn`, `jupyterlab`, `ipykernel`, `ipywidgets`
- **Testing:** `pytest`

---

## 6. Setup & Execution

### Environment Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download(['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4'], download_dir=r'.venv\nltk_data')"
python -m ipykernel install --sys-prefix --name plagiascan --display-name "Python 3.11 (PlagiaScan)"
```

### Dataset Setup
Place extracted `PAN-PC-11` folders (`part1/`, `part2/`) under `data/raw/PAN-PC-11/` and configure the active profile (`development` by default) in `config.yaml`.

### Notebook Execution Order (Kernel: `Python 3.11 (PlagiaScan)`)
All six notebooks executed cleanly end-to-end (`exit=0`, `0` cell errors) with saved outputs:

| Notebook | Purpose | Sequential Runtime | Key Saved Outputs |
| :--- | :--- | :---: | :--- |
| [`notebooks/01_dataset_exploration.ipynb`](notebooks/01_dataset_exploration.ipynb) | Corpus audit & length/category EDA (`26,939` records) | `105.8s` | `corpus_*_audit.parquet`, `corpus_audit_summary.json`, `01_eda_*.png` |
| [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb) | Leakage-safe connected-component split (`6,251` pairs) | `104.7s` | `{train,val,test,all}_pairs.parquet`, `02_split_distribution.png` |
| [`notebooks/03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb) | Fit `train` TF-IDF, extract 9 features + MiniLM `.npz` cache | `188.7s` | `{train,val,test,all}_features.parquet`, `tfidf_extractors.joblib`, `03_features_summary.png` |
| [`notebooks/04_model_training.ipynb`](notebooks/04_model_training.ipynb) | 3-fold `StratifiedGroupKFold` tuning & feature ablation | `79.9s` | `models/best_*.joblib`, `model_*.joblib`, `validation_ablation_results.csv`, `04_validation_ablation.png` |
| [`notebooks/05_model_evaluation.ipynb`](notebooks/05_model_evaluation.ipynb) | Untouched test metrics, ROC/PR, errors, `Recall@K` & spans | `38.0s` | `results/model_comparison.csv`, `evaluation_metrics.json`, `05_*.png` (7 charts) |
| [`notebooks/06_plagiarism_detection_demo.ipynb`](notebooks/06_plagiarism_detection_demo.ipynb) | Zero-retraining interactive demo + `10,419`-doc corpus check | `18.2s` | Interactive widget, 4 showcase cases, similarity charts, `<mark>` highlights |

### Automated Verification
```powershell
.\.venv\Scripts\pytest.exe -v tests
```

---

## 7. Actual Observed Model Performance & Benchmarks

### A. Validation Ablation Study (`models/validation_ablation_results.csv`, `val` = `938` pairs)

| Feature Set | Model | Features | Val Acc | Val Prec | Val Rec | Val F1 | Val ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexical` | `tfidf_threshold` (`0.15`) | 8 | 0.9446 | 0.9939 | 0.8667 | 0.9259 | 0.9890 |
| `lexical` | `logistic_regression` (`C=10`) | 8 | 0.9776 | 0.9758 | 0.9680 | 0.9719 | 0.9971 |
| `lexical` | **`random_forest`** (`100` trees, `depth=16`) | 8 | **0.9904** | **0.9946** | **0.9813** | **0.9879** | 0.9964 |
| `lexical` | `svm` (`rbf`, `C=10`) | 8 | 0.9808 | 0.9945 | 0.9573 | 0.9755 | 0.9958 |
| `semantic` | `tfidf_threshold` (`0.50`) | 1 | 0.9371 | 0.9489 | 0.8907 | 0.9188 | 0.9791 |
| `semantic` | `logistic_regression` | 1 | 0.9339 | 0.9108 | 0.9253 | 0.9180 | 0.9791 |
| `semantic` | `random_forest` | 1 | 0.9339 | 0.9510 | 0.8800 | 0.9141 | 0.9761 |
| `semantic` | `svm` (`linear`, `C=10`) | 1 | 0.9360 | 0.9674 | 0.8693 | 0.9157 | 0.9791 |
| `combined` | `tfidf_threshold` (`0.15`) | 9 | 0.9446 | 0.9939 | 0.8667 | 0.9259 | 0.9890 |
| `combined` | `logistic_regression` (`C=10`) | 9 | 0.9776 | 0.9758 | 0.9680 | 0.9719 | **0.9972** |
| `combined` | **`random_forest`** (`100` trees, `depth=16`) | 9 | **0.9883** | 0.9919 | **0.9787** | **0.9852** | 0.9963 |
| `combined` | `svm` (`rbf`, `C=10`) | 9 | 0.9829 | **0.9945** | 0.9627 | 0.9783 | 0.9960 |

### B. Untouched Test Set Classification (`results/model_comparison.csv`, `test` = `938` pairs across `187` groups)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Confusion (`TN / FP / FN / TP`) | Infer Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`random_forest`** | **0.9915** | 0.9920 | **0.9867** | **0.9893** | **0.9987** | 0.9965 | `560 / 3 / 5 / 370` | 0.0158s |
| `svm` (`rbf`, `C=10`) | 0.9883 | **0.9946** | 0.9760 | 0.9852 | 0.9986 | 0.9964 | `561 / 2 / 9 / 366` | 0.0189s |
| `logistic_regression` | 0.9861 | 0.9892 | 0.9760 | 0.9826 | 0.9985 | **0.9981** | `559 / 4 / 9 / 366` | 0.0009s |
| `tfidf_threshold` (`0.15`) | 0.9435 | 0.9879 | 0.8693 | 0.9248 | 0.9919 | 0.9894 | `559 / 4 / 49 / 326` | 0.0001s |

- **Gini Feature Importance (`random_forest`):** `char_tfidf_cosine` (`0.4444`), `word_tfidf_cosine` (`0.2538`), `jaccard_bigram` (`0.1191`), `semantic_cosine` (`0.0776`), `jaccard_unigram` (`0.0350`), `length_ratio` (`0.0298`), `dice_similarity` (`0.0195`), `token_containment` (`0.0127`), `normalized_levenshtein` (`0.0080`).
- **Category & Hard-Subset Recall (`test_features.parquet`):**
  - `random_forest` by PAN category: `artificial (high)` (`n=210`, `Recall=0.9810`, `F1=0.9904`), `artificial (low)` (`n=154`, `Recall=0.9935`, `F1=0.9967`), `artificial (none)` (`n=7`, `1.0000`), `simulated (simulated)` (`n=4`, `1.0000`), `none` negatives (`n=563`, `Specificity=0.9947`).
  - On `high` + `simulated` positives (`214` pairs), supervised ML outperforms `tfidf_threshold` (`0.7897` recall): `random_forest` (`0.9813`), `svm` (`0.9626`), and `logistic_regression` (`0.9579`). On topic-matched `hard_negative` pairs (`188` pairs), specificity reaches `0.9840` (`random_forest`) and `0.9894` (`svm`).

### C. Persistent Corpus Index & Separate Detection Engine Evaluation (`results/detection_engine_evaluation.json`)
- **Persistent `PAN-PC-11` English Source Index (`indexes/`):** Built over all **`10,419`** English source books (`vocab_size=60,000`, `nnz=37,768,990`, `206.9 MB` compressed matrix) in `384.61s` (`5.220s` disk reload).
- **Standalone Retrieval `Recall@K` (`50` real test passages vs. `10,419` indexed books):** `Recall@1 = 0.58`, `Recall@5 = 0.68`, `Recall@10 = 0.76`, `Recall@20 = 0.80` (and `0.68 / 0.76 / 0.76 / 0.84` on Notebook 05's `25`-query / `225`-doc pool).
- **Direct Document-Pair Span Localization (`compare_files` on `5` short PAN test pairs vs. XML gold offsets):** `char_precision = 0.5702`, `char_recall = 1.0000`, `char_f1 = 0.7091`.
- **End-to-End 10-Document Evaluation (`<= 20,000` chars vs. `10,419` indexed books, `top_k=10`):**
  - Segment-aware retrieval `Recall@1/5/10/20`: `0.25 / 0.45 / 0.50 / 0.65`.
  - Character-span localization (`mean_char_precision / mean_char_recall / mean_char_f1`): `0.3938 / 0.3116 / 0.3226` (reaching `char_f1 = 0.857` on `suspicious-document06615` and `0.856` on `suspicious-document04040` when retrieved cleanly, vs `0.000` when sparse retrieval misses the gold source).

### D. Automated Tests (`tests/`)
- **`pytest -v tests`:** **`28 passed`** across `test_dataset.py`, `test_preprocessing.py`, `test_features.py`, `test_models.py`, `test_evaluation.py`, `test_detector.py`, and `test_environment.py`.

---

## 8. Known Limitations
1. **Development Profile Sample Size:** Experiments used the laptop-sized `development` subset (`1,000` external suspicious docs -> `6,251` pairs) rather than all `11,093` external suspicious docs (`49,620` annotations) under the `full` profile.
2. **Skew Toward Artificial Lexical Obfuscation:** In the sampled validation/test splits, `371/375` positives are `artificial` lexical obfuscations and only `4/375` are `simulated` human paraphrases. Consequently, `random_forest` weights character/word n-grams (`~81.7%` Gini importance total) much higher than `semantic_cosine` (`7.76%`), making extreme zero-lexical-overlap paraphrases harder to catch reliably when subword similarity approaches zero.
3. **Full-Book TF-IDF Retrieval Dilution (`10,419` Books):** Indexing multi-megabyte books (up to `8.2 MB`) as single sparse vectors dilutes short plagiarized passages (`Recall@10 = 0.50` on multi-passage test documents), which directly bounds end-to-end character recall (`mean_char_f1 = 0.3226`).
4. **Window Granularity in Passage Localization:** Sliding `80`-word windows achieve `1.0000` character recall in pairwise comparison but over-capture surrounding non-plagiarized tokens (`char_precision = 0.5702` across 5 PAN XML gold comparisons).
5. **English-Only Pipeline & Unannotated Negatives:** The index (`10,419` `en` docs) and `all-MiniLM-L6-v2` embeddings filter for English; randomly sampled unannotated negatives may occasionally contain common boilerplate or shared expressions.
6. **Decision Support Notice:** Model scores and matched-text coverage are assistive indicators requiring human review and do not represent a plagiarism percentage.

---

## 9. Future Scope
- Index source documents at the paragraph/passage level with dense ANN retrieval (`FAISS` / `HNSW`) to eliminate full-book TF-IDF dilution.
- Add multilingual sentence encoders (e.g., `paraphrase-multilingual-MiniLM-L12-v2`) to support `de`/`es` -> `en` translation annotations (`6,654` annotations in `PAN-PC-11`).
- Train or calibrate semantic-weighted ensembles on larger human-paraphrased datasets (e.g., full `PAN-PC-11` `simulated` subset / PAWS) and filter properly cited bibliography/quotation blocks before scoring.

---

## 10. References
1. Potthast, M., Stein, B., Barrón-Cedeño, A., & Rosso, P. (2010). *An Evaluation Framework for Plagiarism Detection*. COLING 2010.
2. PAN Plagiarism Corpus 2011 (`PAN-PC-11`). Webis Group, Bauhaus-Universität Weimar & UPV (`https://pan.webis.de`).
3. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12.

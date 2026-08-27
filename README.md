# UCI Cervical Cancer Risk Factors

Machine learning pipeline and interactive dashboard for **Biopsy-positive outcome prediction** using the [UCI Cervical Cancer Risk Factors](https://archive.ics.uci.edu/dataset/715/cervical+cancer+risk+factors) dataset.

## Features

- End-to-end ML pipeline with fold-safe cross-validation (5×5 RepeatedStratifiedKFold)
- Model benchmarking: kNN, Logistic Regression, Random Forest, ExtraTrees, Stacking, and more
- Hyperparameter optimization (Optuna) and AutoML challenger (FLAML)
- SHAP-based explainability for the final LogReg-L2 model
- Threshold tuning for clinical recall targets
- Streamlit dashboard for EDA, model comparison, optimization results, and live prediction

## Project Structure

```
├── config/              # Column definitions and pipeline settings
├── src/                 # Core ML pipeline modules
├── streamlit_app/       # Interactive dashboard
├── tests/               # Unit tests
├── results/             # Benchmark outputs, reports, and preprocessed data
├── ciktilar/            # Exported figures and presentation assets
└── run_pipeline.py      # CLI entry point
```

## Requirements

- Python 3.10+
- See `requirements.txt`

## Installation

```bash
git clone https://github.com/inciciftci/UCI_CervicalCancer_RiskFactors.git
cd UCI_CervicalCancer_RiskFactors

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Run the full benchmark (production mode)

```bash
python run_pipeline.py
```

### Fast benchmark (subset of models)

```bash
python run_pipeline.py --fast
```

### Additional pipeline stages

```bash
python run_pipeline.py --optimize-logreg          # Optuna HPO for LogReg-L2
python run_pipeline.py --flaml-challenger       # FLAML AutoML experiment
python run_pipeline.py --explain-final-model    # SHAP explainability
python run_pipeline.py --tune-thresholds        # Threshold tuning
python run_pipeline.py --paired-finalists       # LogReg vs ExtraTrees comparison
python run_pipeline.py --export-ciktilar        # Export presentation figures
```

### Streamlit dashboard

```bash
streamlit run streamlit_app/app.py
```

### Tests

```bash
pytest tests/
```

## Data

The pipeline downloads the UCI dataset automatically via `ucimlrepo`. Preprocessed outputs are saved under `results/preprocessed/`.

## License

This project is for academic and research purposes. Please cite the original UCI dataset if you use this work.

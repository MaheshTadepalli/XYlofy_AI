# Sales Forecasting & Demand Intelligence System

This folder contains the complete Week 3 & Week 4 internship submission.

## Files
- `analysis.ipynb` - complete task-by-task notebook
- `train.csv` - Superstore dataset
- `vgsales.csv` - supplementary dataset
- `app.py` - Streamlit dashboard
- `requirements.txt` - dependencies for Colab/Streamlit Cloud
- `summary.pdf` - executive business report
- `charts/` - generated chart images
- `data/` - generated model and dashboard outputs
- `src/sales_forecasting_utils.py` - reusable cleaning, feature engineering, modeling, anomaly, and clustering functions

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud, push this folder to GitHub and select `app.py` as the app entry point.

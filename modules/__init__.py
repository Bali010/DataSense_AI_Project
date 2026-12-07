"""DataSense AI analysis engine.

The Streamlit file (app.py) only handles the user interface. All analysis
logic lives in these modules so it can be unit-tested without a browser:

    data_loader    reading files, column typing, problem-type suggestion
    data_quality   missing values, duplicates, outliers, quality score
    eda            descriptive statistics, distributions, correlations
    insights       rule-based automated insights
    preprocessing  feature preparation and the scikit-learn preprocessing pipeline
    automl         model zoo, cross-validation, tuning, overfitting analysis
    explain        feature importance and evaluation details
    reporting      TXT/HTML reports and model export
"""

__version__ = "2.0.0"

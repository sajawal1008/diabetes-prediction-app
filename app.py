import gzip

with gzip.open("random_forest_model.joblib.gz", "rb") as f:
    rf = joblib.load(f)
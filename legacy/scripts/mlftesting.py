import mlflow

mlflow.set_tracking_uri("sqlite:///data/mlflow.db")

# svi runovi iz svih eksperimenata
runs = mlflow.search_runs(search_all_experiments=True)
runs.to_csv("mlflow_runs.csv", index=False)
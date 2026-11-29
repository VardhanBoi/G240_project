"""Model building blocks. The whole preprocessing lives INSIDE the sklearn Pipeline,
so the service can pass raw fields and the same steps run as in training."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REGRESSORS = {"ridge": Ridge, "random_forest": RandomForestRegressor,
              "gradient_boosting": GradientBoostingRegressor}


def build_pipeline(model_name, model_params, numeric, categorical, random_state=42):
    if model_name not in REGRESSORS:
        raise ValueError(f"unknown model '{model_name}', choose from {list(REGRESSORS)}")
    kwargs = dict(model_params)
    if model_name != "ridge":
        kwargs.setdefault("random_state", random_state)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("pre", pre), ("reg", REGRESSORS[model_name](**kwargs))])


def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))


def time_split(df, date_col, valid_fraction):
    """Oldest rows train, newest rows validate (no peeking into the future)."""
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    cut = int(round(len(d) * (1 - valid_fraction)))
    return d.iloc[:cut], d.iloc[cut:]


def features_of(df, params):
    cols = params["data"]["numeric"] + params["data"]["categorical"]
    return df[cols]


def fit_and_score(exp, train_df, valid_df, params):
    """Fit one experiment from params.yaml; return (pipeline, mae_train, mae_valid)."""
    d, t = params["data"], params["data"]["target"]
    pipe = build_pipeline(exp["model"], exp.get("params", {}), d["numeric"], d["categorical"],
                          params["training"]["random_state"])
    pipe.fit(features_of(train_df, params), train_df[t])
    return (pipe, mae(train_df[t], pipe.predict(features_of(train_df, params))),
            mae(valid_df[t], pipe.predict(features_of(valid_df, params))))

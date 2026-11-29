"""v1 on later.csv: overall MAE and MAE per group (harbour)."""
import pandas as pd

from fishcatch.cleaning import normalise_categories
from fishcatch.config import path_of
from fishcatch.modeling import features_of, mae


def load_later(params):
    df = normalise_categories(pd.read_csv(path_of("later_csv", params)), params)
    df[params["data"]["date_col"]] = pd.to_datetime(df[params["data"]["date_col"]])
    return df.sort_values(params["data"]["date_col"], kind="mergesort").reset_index(drop=True)


def mae_by_group(model, df, params):
    t, g = params["data"]["target"], params["data"]["group_col"]
    return {str(k): mae(sub[t], model.predict(features_of(sub, params))) for k, sub in df.groupby(g)}


def worst_group(by_group):
    return max(by_group, key=by_group.get)

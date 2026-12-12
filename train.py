import json
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split

from src.model import (FEATURES, METRICS_PATH, MODEL_PATH, MODEL_VERSION, TARGET, build_model,
                       load_data)

SEED = 42
GRID = {"max_depth": [4, 5, 6], "min_samples_leaf": [10, 20]}
SCORING = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}


def scores(model, X, y):
    p = model.predict(X)
    return {"r2": r2_score(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
            "mae": mean_absolute_error(y, p)}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)

    baselines = {
        "Predict the average": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Boosting, default settings": GradientBoostingRegressor(random_state=SEED),
        "Random forest": RandomForestRegressor(300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    }
    comparison = {}
    for name, m in baselines.items():
        r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
        comparison[name] = {"cv_r2": float(r["test_r2"].mean()),
                            "cv_rmse": float(-r["test_rmse"].mean())}

    gs = GridSearchCV(build_model(), GRID, cv=cv, scoring=SCORING, refit="rmse",
                      return_train_score=True, n_jobs=-1).fit(X_tr, y_tr)
    best = gs.best_estimator_
    i = gs.best_index_
    cv_train_r2 = float(gs.cv_results_["mean_train_r2"][i])
    comparison["Boosting, tuned"] = {"cv_r2": float(gs.cv_results_["mean_test_r2"][i]),
                                     "cv_rmse": float(-gs.cv_results_["mean_test_rmse"][i])}

    train, test = scores(best, X_tr, y_tr), scores(best, X_te, y_te)
    print({k: {m: round(v, 4) for m, v in d.items()} for k, d in comparison.items()})
    print("best:", gs.best_params_, "trees used:", best.n_estimators_)
    print("train", {k: round(v, 4) for k, v in train.items()}, "| cv train R2", round(cv_train_r2, 4))
    print("test ", {k: round(v, 4) for k, v in test.items()})

    final = build_model(**gs.best_params_).fit(X, y)  # refit on all readings for the app
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "best_params": gs.best_params_,
        "trees_used": int(best.n_estimators_), "comparison": comparison,
        "train": train, "cv_train_r2": cv_train_r2, "test": test,
        "rows": len(df), "test_rows": len(X_te), "mean_output": float(y.mean()),
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                              "median": float(X[c].median())} for c in FEATURES}},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()

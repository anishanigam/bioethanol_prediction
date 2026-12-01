"""
Step 3 - Model training, comparison and selection.

* Regression  : ethanol titer (g/L), trained on log1p(titer) via TransformedTargetRegressor
* Classifier  : titer class Low (<10 g/L) / Medium (10-40) / High (>=40)
* Validation  : stratified 80/20 hold-out + repeated 5-fold CV on the training part
                + GroupKFold by source paper (strict test of generalisation to unseen studies)
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
                              VotingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import (GroupKFold, RepeatedKFold, RepeatedStratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split, RandomizedSearchCV)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from .config import CLEAN_CSV, FEATURES_CSV, METRICS_JSON, MODELS, RANDOM_STATE
from .features import CATEGORICAL, FEATURES, NUMERIC_FEATURES, PASSTHROUGH_FEATURES, build_model_table

warnings.filterwarnings("ignore")
CLASS_ORDER = ["Low", "Medium", "High"]


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", PASSTHROUGH_FEATURES),
    ])


def reg_pipe(model):
    return TransformedTargetRegressor(regressor=Pipeline([("prep", preprocessor()), ("model", model)]),
                                      func=np.log1p, inverse_func=np.expm1)


def clf_pipe(model):
    return Pipeline([("prep", preprocessor()), ("model", model)])


REGRESSORS = {
    "Ridge Regression": Ridge(alpha=3.0),
    "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=5, weights="distance"),
    "Support Vector Regression": SVR(C=3.0, epsilon=0.1),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
    "Extra Trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                                   random_state=RANDOM_STATE),
    "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=2, reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
    "Voting Ensemble (ET+RF+KNN+SVR)": VotingRegressor([
        ("et", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1)),
        ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1)),
        ("knn", KNeighborsRegressor(n_neighbors=5, weights="distance")),
        ("svr", SVR(C=3.0, epsilon=0.1))]),
}

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    "Support Vector Classifier": SVC(C=3.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=1, class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                    random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                             random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
}


def reg_metrics(y, p):
    return dict(R2=float(r2_score(y, p)), MAE=float(mean_absolute_error(y, p)),
                RMSE=float(np.sqrt(mean_squared_error(y, p))))


def run():
    clean = pd.read_csv(CLEAN_CSV)
    table, fb = build_model_table(clean)
    table.to_csv(FEATURES_CSV, index=False)
    print(f"[train] model-ready table: {table.shape} -> {FEATURES_CSV.name}")

    X, y, groups = table[FEATURES], table["ethanol_titer_gL"].values, table["paper_id"].values
    y_cls = table["titer_class"].values
    y_cls_num = np.array([CLASS_ORDER.index(c) for c in y_cls])

    X_tr, X_te, y_tr, y_te, c_tr, c_te, g_tr, g_te = train_test_split(
        X, y, y_cls_num, groups, test_size=0.2, stratify=y_cls_num, random_state=RANDOM_STATE)

    # ---------------------------------------------------------------- regression comparison
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=5)
    reg_rows = []
    for name, model in REGRESSORS.items():
        pipe = reg_pipe(model)
        cv = cross_validate(pipe, X_tr, y_tr, cv=rkf, scoring=["r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"])
        gcv = cross_validate(pipe, X, y, cv=gkf, groups=groups, scoring=["r2", "neg_mean_absolute_error"])
        pipe.fit(X_tr, y_tr)
        test = reg_metrics(y_te, pipe.predict(X_te))
        train = reg_metrics(y_tr, pipe.predict(X_tr))
        reg_rows.append(dict(Model=name, CV_R2=cv["test_r2"].mean(), CV_R2_std=cv["test_r2"].std(),
                             CV_MAE=-cv["test_neg_mean_absolute_error"].mean(),
                             CV_RMSE=-cv["test_neg_root_mean_squared_error"].mean(),
                             Train_R2=train["R2"], Test_R2=test["R2"], Test_MAE=test["MAE"], Test_RMSE=test["RMSE"],
                             GroupCV_R2=gcv["test_r2"].mean(), GroupCV_MAE=-gcv["test_neg_mean_absolute_error"].mean()))
        print(f"  [reg] {name:<26} CV R2={cv['test_r2'].mean():.3f}  Test R2={test['R2']:.3f}  MAE={test['MAE']:.2f}")
    reg_df = pd.DataFrame(reg_rows).sort_values("CV_R2", ascending=False).reset_index(drop=True)

    # ---------------------------------------------------------------- hyper-parameter tuning of the best tree ensemble
    best_name = reg_df.iloc[0]["Model"]
    search_spaces = {
        "K-Nearest Neighbours": {"regressor__model__n_neighbors": [3, 4, 5, 6, 8, 10], "regressor__model__weights": ["uniform", "distance"],
                                 "regressor__model__p": [1, 2]},
        "Random Forest": {"regressor__model__n_estimators": [300, 500, 800], "regressor__model__max_depth": [None, 8, 12, 16],
                          "regressor__model__min_samples_leaf": [1, 2, 3], "regressor__model__max_features": [1.0, 0.7, 0.5, "sqrt"]},
        "Extra Trees": {"regressor__model__n_estimators": [300, 500, 800], "regressor__model__max_depth": [None, 8, 12, 16],
                        "regressor__model__min_samples_leaf": [1, 2, 3], "regressor__model__max_features": [1.0, 0.7, 0.5, "sqrt"]},
        "Gradient Boosting": {"regressor__model__n_estimators": [200, 300, 500], "regressor__model__learning_rate": [0.03, 0.05, 0.1],
                              "regressor__model__max_depth": [2, 3, 4], "regressor__model__subsample": [0.7, 0.8, 1.0]},
        "XGBoost": {"regressor__model__n_estimators": [300, 500, 800], "regressor__model__learning_rate": [0.03, 0.05, 0.1],
                    "regressor__model__max_depth": [3, 4, 5, 6], "regressor__model__subsample": [0.7, 0.8, 1.0],
                    "regressor__model__colsample_bytree": [0.6, 0.8, 1.0], "regressor__model__min_child_weight": [1, 2, 4]},
    }
    best_pipe = reg_pipe(REGRESSORS[best_name])
    tuned_params = {}
    if best_name in search_spaces:
        rs = RandomizedSearchCV(best_pipe, search_spaces[best_name], n_iter=20, cv=RepeatedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE), scoring="r2",
                                random_state=RANDOM_STATE, n_jobs=1)
        rs.fit(X_tr, y_tr)
        if rs.best_score_ > reg_df.iloc[0]["CV_R2"]:
            best_pipe, tuned_params = rs.best_estimator_, {k.split("__")[-1]: v for k, v in rs.best_params_.items()}
        print(f"  [tune] {best_name}: tuned CV R2={rs.best_score_:.3f} params={tuned_params}")
    best_pipe.fit(X_tr, y_tr)
    p_te = best_pipe.predict(X_te)
    best_test = reg_metrics(y_te, p_te)
    pd.DataFrame({"actual_gL": y_te, "predicted_gL": p_te}).to_csv(MODELS / "test_predictions.csv", index=False)

    # out-of-fold predictions on all data -> residual quantiles for prediction intervals
    oof = cross_val_predict(best_pipe, X, y, cv=RepeatedKFold(n_splits=5, n_repeats=1, random_state=RANDOM_STATE))
    log_resid = np.log1p(y) - np.log1p(np.clip(oof, 0, None))
    interval = {"q05": float(np.quantile(log_resid, 0.05)), "q25": float(np.quantile(log_resid, 0.25)),
                "q75": float(np.quantile(log_resid, 0.75)), "q95": float(np.quantile(log_resid, 0.95))}
    pd.DataFrame({"actual_gL": y, "oof_pred_gL": oof, "paper_id": groups}).to_csv(MODELS / "oof_predictions.csv", index=False)

    # permutation importance on the hold-out set (original feature names)
    pi = permutation_importance(best_pipe, X_te, y_te, n_repeats=10, random_state=RANDOM_STATE, scoring="r2")
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(MODELS / "feature_importance.csv", index=False)

    final_reg = best_pipe
    final_reg.fit(X, y)  # deploy on all available evidence

    # ---------------------------------------------------------------- classification
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    clf_rows, clf_fitted = [], {}
    for name, model in CLASSIFIERS.items():
        pipe = clf_pipe(model)
        cv = cross_validate(pipe, X_tr, c_tr, cv=rskf, scoring=["accuracy", "f1_macro"])
        pipe.fit(X_tr, c_tr)
        pc = pipe.predict(X_te)
        clf_fitted[name] = pipe
        clf_rows.append(dict(Model=name, CV_Accuracy=cv["test_accuracy"].mean(), CV_F1_macro=cv["test_f1_macro"].mean(),
                             Test_Accuracy=accuracy_score(c_te, pc), Test_Precision=precision_score(c_te, pc, average="macro", zero_division=0),
                             Test_Recall=recall_score(c_te, pc, average="macro", zero_division=0),
                             Test_F1_macro=f1_score(c_te, pc, average="macro")))
        print(f"  [clf] {name:<26} CV F1={cv['test_f1_macro'].mean():.3f}  Test Acc={accuracy_score(c_te, pc):.3f}")
    clf_df = pd.DataFrame(clf_rows).sort_values("CV_F1_macro", ascending=False).reset_index(drop=True)
    best_clf_name = clf_df.iloc[0]["Model"]
    best_clf = clf_fitted[best_clf_name]
    pc = best_clf.predict(X_te)
    cm = confusion_matrix(c_te, pc, labels=[0, 1, 2])
    cls_report = classification_report(c_te, pc, labels=[0, 1, 2], target_names=CLASS_ORDER, output_dict=True, zero_division=0)
    final_clf = clf_pipe(CLASSIFIERS[best_clf_name]).fit(X, y_cls_num)

    # ---------------------------------------------------------------- persist
    joblib.dump(final_reg, MODELS / "regressor.joblib")
    joblib.dump(final_clf, MODELS / "classifier.joblib")
    joblib.dump(fb, MODELS / "feature_builder.joblib")
    reg_df.to_csv(MODELS / "regression_comparison.csv", index=False)
    clf_df.to_csv(MODELS / "classification_comparison.csv", index=False)

    metrics = dict(
        n_records=int(len(table)), n_papers=int(table["paper_id"].nunique()), n_features=len(FEATURES),
        n_train=int(len(X_tr)), n_test=int(len(X_te)),
        best_regressor=best_name, tuned_params={k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in tuned_params.items()},
        best_regressor_test=best_test, best_regressor_groupcv_r2=float(reg_df.iloc[0]["GroupCV_R2"]),
        best_classifier=best_clf_name, confusion_matrix=cm.tolist(), classification_report=cls_report,
        class_order=CLASS_ORDER, interval_log_residuals=interval,
        class_distribution=table["titer_class"].value_counts().to_dict(),
        regression_table=reg_df.round(4).to_dict(orient="records"),
        classification_table=clf_df.round(4).to_dict(orient="records"),
    )
    METRICS_JSON.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"[train] best regressor: {best_name} | test R2={best_test['R2']:.3f} MAE={best_test['MAE']:.2f} g/L")
    print(f"[train] best classifier: {best_clf_name} | test acc={cls_report['accuracy']:.3f}")
    return metrics


if __name__ == "__main__":
    run()

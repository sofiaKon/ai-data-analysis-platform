from frontend.common import *

FARE_RANGES = {
    1: (0.0, 150.0, 60.29),
    2: (0.0, 75.0, 14.25),
    3: (0.0, 70.0, 8.05),
}


def titanic_predictor():
    st.subheader("Passenger Survival Prediction")
    st.caption("Model: XGBoost (Optuna Tuned). Loaded only when predicting.")

    with st.container(border=True):
        left, right = st.columns(2, gap="large")

        with left:
            pclass = st.radio(
                "Passenger Class",
                options=[1, 2, 3],
                format_func=lambda value: f"Class {value}",
                horizontal=True,
                index=2,
                key="titanic_pclass",
            )
            age = st.slider(
                "Age", min_value=0, max_value=100,
                value=29, step=1, key="titanic_age",
            )
            sex = st.radio(
                "Sex", ["male", "female"],
                horizontal=True, key="titanic_sex",
            )

        with right:
            sibsp = st.selectbox(
                "Siblings / Spouses (SibSp)",
                options=list(range(0, 9)),
                index=0,
                key="titanic_sibsp",
            )
            st.caption(
                "How many siblings or spouses were traveling with the passenger?"
            )
            parch = st.selectbox(
                "Parents / Children (Parch)",
                options=list(range(0, 7)),
                index=0,
                key="titanic_parch",
            )
            st.caption(
                "How many parents or children were traveling with the passenger?"
            )
            min_fare, max_fare, median_fare = FARE_RANGES[pclass]
            fare = st.slider(
                "Ticket Fare",
                min_value=min_fare,
                max_value=max_fare,
                value=median_fare,
                step=0.5,
                key=f"titanic_fare_class_{pclass}",
            )
            st.caption(
                f"Typical fare for Class {pclass}: {median_fare:.2f}. "
                "The slider shows an approximate range."
            )
            embarked = st.radio(
                "Port of Embarkation",
                options=["S", "C", "Q"],
                format_func=lambda port: {
                    "S": "S — Southampton",
                    "C": "C — Cherbourg",
                    "Q": "Q — Queenstown",
                }[port],
                horizontal=True,
                key="titanic_embarked",
            )

        submitted = st.button("Predict Survival",
                              type="primary", key="titanic_predict")

    if submitted:
        try:
            result = predict_survival(
                pclass=pclass, sex=sex, age=age, sibsp=sibsp,
                parch=parch, fare=fare, embarked=embarked,
            )
            st.session_state["titanic_prediction_result"] = result
        except Exception as exc:
            st.session_state.pop("titanic_prediction_result", None)
            st.error(f"Prediction unavailable: {exc}")

    result = st.session_state.get("titanic_prediction_result")
    if result is not None:
        if result["prediction"] == 1:
            st.success("Predicted outcome: Survived")
        else:
            st.warning("Predicted outcome: Did not survive")
        probability = result.get("survival_probability")
        if probability is not None:
            st.metric("Survival Probability", f"{probability:.1%}")
            st.progress(max(0.0, min(1.0, probability)))


@st.cache_data(show_spinner=False)
def _read_report(path, modified_time):
    return pd.read_csv(path)


def titanic_model_analysis():
    st.header("Titanic — Model Evaluation & Optimization")
    baseline_path = REPORTS / "titanic" / "titanic_baseline_5fold.csv"
    tuned_path = REPORTS / "titanic" / "titanic_tuned_5fold.csv"
    comparison_path = REPORTS / "titanic" / "titanic_optuna_comparison.csv"
    params_path = REPORTS / "titanic" / "titanic_best_parameters.csv"
    required = [baseline_path, tuned_path, comparison_path]
    missing = [str(path.relative_to(ROOT))
               for path in required if not path.is_file()]
    if missing:
        st.error("Missing report files: " + ", ".join(missing))
        return

    baseline = _read_report(str(baseline_path), baseline_path.stat().st_mtime)
    tuned = _read_report(str(tuned_path), tuned_path.stat().st_mtime)
    comparison = _read_report(str(comparison_path),
                              comparison_path.stat().st_mtime)
    metric_names = ["F1-Score", "AUROC", "PR_AUC", "Recall (재현율)",
                    "Precision (정밀도)", "FPR (오탐률)", "FN+FP (오분류 수)"]
    if not all(col in baseline.columns and col in tuned.columns for col in ["Model", *metric_names]):
        st.error("Unexpected column names in the 5-fold reports.")
        return
    for df in [baseline, tuned]:
        for col in metric_names:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    best_row = tuned.loc[tuned["F1-Score"].idxmax()]
    best_name = str(best_row["Model"])
    original = baseline.loc[baseline["Model"] == best_name].iloc[0]
    f1_gain = best_row["F1-Score"] - original["F1-Score"]

    a, b, c, d = st.columns(4)
    a.metric("Models evaluated", len(tuned))
    b.metric("Best tuned model", best_name)
    c.metric("5-Fold F1-score",
             f"{best_row['F1-Score']:.4f}", f"+{f1_gain:.4f} vs baseline")
    d.metric("5-Fold ROC-AUC", f"{best_row['AUROC']:.4f}")
    st.caption("Reported values are aggregated 5-fold cross-validation results, not scores on the unlabeled Titanic test.csv.")

    section = st.radio("Section", ['Overview', 'Baseline vs Optuna', 'Cross-Validation',
                       'Model Diagnostics', 'Hyperparameters'], horizontal=True, key="titanic_analysis_section")
    if section == 'Overview':

        st.subheader("Tuned Model Performance — Optuna")
        if not display_saved_image(
            [FIGURES / "titanic_tuned_model_comparison.png"],
            "Optuna-tuned 5-fold cross-validation results. XGBoost has the highest F1-score."
        ):
            st.info(
                "Saved tuned comparison chart not found; the live chart below uses the tuned CSV.")
        st.caption(
            "Model selection is based on the tuned 5-fold F1-score. "
            "The older model_comparison.png chart belongs to the baseline experiment and is not used here."
        )
        st.subheader("Tuned Model Leaderboard")
        leaderboard = tuned.sort_values("F1-Score", ascending=False).rename(columns={
            "Recall (재현율)": "Recall", "Precision (정밀도)": "Precision",
            "FPR (오탐률)": "False Positive Rate", "FN+FP (오분류 수)": "Mean Errors / Fold",
            "PR_AUC": "PR-AUC", "AUROC": "ROC-AUC", "F1-Score": "F1-score"
        })
        st.dataframe(leaderboard.style.format({
            "Recall": "{:.4f}", "Precision": "{:.4f}", "False Positive Rate": "{:.4f}",
            "Mean Errors / Fold": "{:.1f}", "PR-AUC": "{:.4f}", "ROC-AUC": "{:.4f}", "F1-score": "{:.4f}"
        }), use_container_width=True, hide_index=True)
        st.info(f"{best_name} ranks first by F1-score ({best_row['F1-Score']:.4f}). "
                "The best model is selected using F1-score, which balances precision and recall.")
        st.subheader("Performance across models")
        metric = st.selectbox("Evaluation metric", ["F1-Score", "AUROC", "PR_AUC",
                                                    "Recall (재현율)", "Precision (정밀도)", "FPR (오탐률)"], key="titanic_metric_choice")
        values = tuned.sort_values(metric, ascending=metric == "FPR (오탐률)")
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        bars = ax.barh(values["Model"], values[metric])
        for bar, name in zip(bars, values["Model"]):
            if name != best_name:
                bar.set_alpha(0.45)
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f" {bar.get_width():.4f}", va="center", fontsize=9)
        ax.set_xlim(0, max(1.0, float(values[metric].max()) * 1.16))
        ax.set_xlabel(metric)
        ax.grid(axis="x", alpha=0.15)
        fig.tight_layout()
        display_figure(fig)
        st.caption(
            "Lower is better for False Positive Rate; higher is better for the other metrics.")

    elif section == 'Baseline vs Optuna':

        st.subheader("Before and after Optuna")
        selected = st.selectbox("Compare metric", ["F1-Score", "AUROC", "PR_AUC",
                                                   "Recall (재현율)", "Precision (정밀도)", "FPR (오탐률)"], key="titanic_optuna_metric")
        joined = baseline[["Model", selected]].merge(
            tuned[["Model", selected]], on="Model", suffixes=("_Baseline", "_Tuned"))
        positions = np.arange(len(joined))
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(positions - 0.19,
               joined[f"{selected}_Baseline"], 0.38, label="Baseline")
        ax.bar(positions + 0.19,
               joined[f"{selected}_Tuned"], 0.38, label="Optuna Tuned")
        ax.set_xticks(positions)
        ax.set_xticklabels(joined["Model"], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(selected)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.15)
        fig.tight_layout()
        display_figure(fig)
        st.subheader("F1-score improvements")
        delta = baseline[["Model", "F1-Score"]].merge(
            tuned[["Model", "F1-Score"]], on="Model", suffixes=("_Baseline", "_Tuned"))
        delta["F1 improvement"] = delta["F1-Score_Tuned"] - \
            delta["F1-Score_Baseline"]
        st.dataframe(delta.sort_values("F1 improvement", ascending=False).style.format({
            "F1-Score_Baseline": "{:.4f}", "F1-Score_Tuned": "{:.4f}",
            "F1 improvement": "{:+.4f}"
        }), use_container_width=True, hide_index=True)
        biggest = delta.loc[delta["F1 improvement"].idxmax()]
        st.info(f"Largest F1 gain: {biggest['Model']} ({biggest['F1 improvement']:+.4f}). "
                f"Highest final F1: {best_name} ({best_row['F1-Score']:.4f}). "
                "A better F1-score does not necessarily mean every other metric improves.")

    elif section == 'Cross-Validation':

        st.subheader("Stratified 5-Fold Cross-Validation")
        st.write("Each experiment evaluates the model across five stratified folds. "
                 "The CSV files contain aggregate results, not individual fold scores, "
                 "so fold-level variance cannot be reconstructed from them.")
        phase = st.radio("Training stage", ["Baseline", "Optuna Tuned"], horizontal=True,
                         key="titanic_cv_phase")
        current = baseline if phase == "Baseline" else tuned
        st.dataframe(current, use_container_width=True, hide_index=True)
        st.caption(
            "FN+FP is the average number of classification errors per fold, not the total error count.")
        st.subheader("Error reduction")
        errors = baseline[["Model", "FN+FP (오분류 수)"]].merge(
            tuned[["Model", "FN+FP (오분류 수)"]], on="Model", suffixes=("_Baseline", "_Tuned"))
        errors["Fewer errors / fold"] = (errors["FN+FP (오분류 수)_Baseline"] -
                                         errors["FN+FP (오분류 수)_Tuned"])
        st.dataframe(errors.style.format({
            "FN+FP (오분류 수)_Baseline": "{:.1f}",
            "FN+FP (오분류 수)_Tuned": "{:.1f}",
            "Fewer errors / fold": "{:+.1f}"
        }), use_container_width=True, hide_index=True)
        st.info(f"For {best_name}, mean errors per fold fell from "
                f"{original['FN+FP (오분류 수)']:.1f} to "
                f"{best_row['FN+FP (오분류 수)']:.1f}.")

    elif section == 'Model Diagnostics':

        st.subheader("Model Diagnostics — Stratified 5-Fold OOF")
        st.caption(
            "Diagnostic curves compare six Optuna-tuned models using pooled "
            "out-of-fold predictions. The confusion matrix refers to XGBoost only."
        )

        st.markdown("#### XGBoost Confusion Matrix")
        matrix_col, explanation_col = st.columns([1, 1], gap="large")
        with matrix_col:
            display_compact_image(
                FIGURES / "titanic_confusion_matrix.png", width=440
            )
        with explanation_col:
            st.markdown("**Out-of-fold classification results**")
            cm_values = pd.DataFrame(
                [[501, 48], [87, 255]],
                index=["Actual: Did not survive", "Actual: Survived"],
                columns=["Predicted: Did not survive", "Predicted: Survived"],
            )
            st.dataframe(cm_values, use_container_width=True)
            st.caption(
                "501 true negatives, 48 false positives, 87 false negatives "
                "and 255 true positives. These are pooled out-of-fold counts."
            )

        st.divider()
        st.markdown("#### ROC and Precision–Recall Comparison")
        roc_col, pr_col = st.columns(2, gap="medium")
        with roc_col:
            st.markdown("**ROC curves — all six models**")
            display_compact_image(
                FIGURES / "titanic_roc_all_models.png", width=560
            )
            st.caption(
                "XGBoost achieved the highest ROC-AUC (0.8824), meaning it is "
                "slightly better at distinguishing survivors from non-survivors."
            )
        with pr_col:
            st.markdown("**Precision–Recall curves — all six models**")
            display_compact_image(
                FIGURES / "titanic_pr_all_models.png", width=560
            )
            st.caption(
                "Random Forest achieved the highest Average Precision (0.8568), "
                "meaning it is slightly better at identifying survivors while "
                "keeping incorrect survival predictions low."
            )

        st.markdown("#### Pooled Out-of-Fold Metrics")
        oof_path = REPORTS / "titanic" / "titanic_oof_curve_metrics.csv"
        if oof_path.is_file():
            oof_df = _read_report(str(oof_path), oof_path.stat().st_mtime)
            required_oof = {"Model", "OOF_AUROC", "OOF_AP"}
            if required_oof.issubset(oof_df.columns):
                oof_df = oof_df.sort_values("OOF_AUROC", ascending=False)
                st.dataframe(
                    oof_df.style.format({
                        "OOF_AUROC": "{:.4f}", "OOF_AP": "{:.4f}"
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning("Unexpected columns in the OOF metrics report.")
        else:
            st.info("OOF metrics CSV not found. Run evaluate_models.py first.")

        st.info(
            "XGBoost leads on tuned 5-fold F1-score and pooled OOF ROC-AUC. "
            "Random Forest leads on pooled OOF Average Precision. "
            "Pooled OOF scores are not identical to the mean of fold scores."
        )

        with st.expander("Additional model comparison figures"):
            extra_figures = [
                ("titanic_f1_comparison.png", "F1-score: baseline vs tuned"),
                ("titanic_auroc_comparison.png", "ROC-AUC: baseline vs tuned"),
                ("titanic_prauc_comparison.png", "PR-AUC: baseline vs tuned"),
            ]
            for filename, label in extra_figures:
                st.markdown(f"**{label}**")
                display_compact_image(FIGURES / filename, width=700)

    elif section == 'Hyperparameters':

        st.subheader("Baseline → Optuna Search → Best Parameters")
        st.caption(
            "Baseline settings are taken from titanic/train.py (the 5-fold experiment), "
            "not from the earlier train_baseline.py holdout experiment. "
            "Optuna used 50 trials per model and stratified 5-fold CV, optimizing F1-score."
        )

        baseline_settings = {
            "KNN": {
                "n_neighbors": 5, "weights": "uniform", "p": 2,
            },
            "Logistic Regression": {
                "C": 1.0, "penalty": "l2", "solver": "liblinear", "max_iter": 1000,
            },
            "Naive Bayes": {
                "var_smoothing": 1e-9,
            },
            "Decision Tree": {
                "criterion": "gini", "max_depth": None,
                "min_samples_split": 2, "min_samples_leaf": 1,
            },
            "Random Forest": {
                "n_estimators": 100, "max_depth": None,
                "min_samples_split": 2, "min_samples_leaf": 1,
                "max_features": "sqrt",
            },
            "XGBoost": {
                "n_estimators": 100, "max_depth": 6, "learning_rate": 0.3,
                "subsample": 1.0, "colsample_bytree": 1.0,
                "min_child_weight": 1, "gamma": 0.0,
            },
        }
        search_spaces = {
            "KNN": {
                "n_neighbors": "3–31 (integer)",
                "weights": "uniform / distance", "p": "1–2 (integer)",
            },
            "Logistic Regression": {
                "C": "0.001–100 (log)", "penalty": "l1 / l2",
            },
            "Naive Bayes": {
                "var_smoothing": "1e-11–1e-5 (log)",
            },
            "Decision Tree": {
                "criterion": "gini / entropy", "max_depth": "2–12",
                "min_samples_split": "2–20", "min_samples_leaf": "1–10",
            },
            "Random Forest": {
                "n_estimators": "100–400 (step 50)", "max_depth": "3–15",
                "min_samples_split": "2–20", "min_samples_leaf": "1–10",
                "max_features": "sqrt / log2",
            },
            "XGBoost": {
                "n_estimators": "50–300 (step 50)", "max_depth": "3–8",
                "learning_rate": "0.01–0.2 (log)", "subsample": "0.6–1.0",
                "colsample_bytree": "0.6–1.0", "min_child_weight": "1–7",
                "gamma": "0.0–0.5",
            },
        }

        if params_path.is_file():
            import json

            params_df = _read_report(
                str(params_path), params_path.stat().st_mtime)
            required_params = {"Model", "Best CV F1", "Best Parameters"}
            if not required_params.issubset(params_df.columns):
                st.error("Unexpected columns in titanic_best_parameters.csv")
            else:
                chosen_model = st.selectbox(
                    "Select model",
                    list(baseline_settings),
                    key="titanic_hyperparameter_model",
                )
                saved = params_df.loc[params_df["Model"] == chosen_model]
                if saved.empty:
                    st.warning(f"No Optuna results for {chosen_model}.")
                else:
                    try:
                        best_params = json.loads(
                            saved.iloc[0]["Best Parameters"])
                    except (ValueError, TypeError) as exc:
                        st.error(f"Cannot read saved parameters: {exc}")
                        best_params = None

                    if isinstance(best_params, dict):
                        rows = []
                        for param_name, baseline_value in baseline_settings[chosen_model].items():
                            rows.append({
                                "Hyperparameter": param_name,
                                "Baseline": str(baseline_value),
                                "Optuna Search Range": search_spaces[chosen_model].get(
                                    param_name, "Not optimized"
                                ),
                                "Best Value": str(best_params.get(param_name, baseline_value)),
                            })
                        st.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.metric(
                            "Best Optuna CV F1-score",
                            f"{float(saved.iloc[0]['Best CV F1']):.4f}",
                        )
                        st.caption(
                            "Values outside the search space remain unchanged. "
                            "Baseline defaults reflect the estimator configuration in train.py."
                        )

                with st.expander("All six models — hyperparameter comparison"):
                    all_rows = []
                    for model_name, baseline_values in baseline_settings.items():
                        record = params_df.loc[params_df["Model"]
                                               == model_name]
                        if record.empty:
                            continue
                        try:
                            optimized = json.loads(
                                record.iloc[0]["Best Parameters"])
                        except (ValueError, TypeError):
                            continue
                        for param_name, baseline_value in baseline_values.items():
                            all_rows.append({
                                "Model": model_name,
                                "Hyperparameter": param_name,
                                "Baseline": str(baseline_value),
                                "Optuna Search Range": search_spaces[model_name].get(
                                    param_name, "Not optimized"
                                ),
                                "Best Value": str(optimized.get(param_name, baseline_value)),
                            })
                    if all_rows:
                        st.dataframe(
                            pd.DataFrame(all_rows),
                            use_container_width=True,
                            hide_index=True,
                        )
        else:
            st.info("titanic_best_parameters.csv not found.")

        st.subheader("Research Conclusion")
        st.write(
            f"Optuna tuning changed the leading {best_name} F1-score from "
            f"{original['F1-Score']:.4f} to {best_row['F1-Score']:.4f} "
            f"(difference {f1_gain:+.4f}). The tuned ROC-AUC is "
            f"{best_row['AUROC']:.4f}, and PR-AUC is {best_row['PR_AUC']:.4f}. "
            "These are cross-validation results, not Kaggle test-set scores."
        )
        st.caption(
            "The saved prediction pipeline is selected by tuned cross-validation F1-score."
        )


def render():
    st.header("Titanic — Survival Prediction & Analysis")
    section = st.radio("Section", ['Survival Prediction', 'EDA',
                       'Model Comparison'], horizontal=True, key="titanic_main_section")
    if section == 'Survival Prediction':

        titanic_predictor()
    elif section == 'EDA':

        st.subheader("Dataset Overview")

        train_path = ROOT / "data" / "titanic" / "train.csv"

        if train_path.exists():
            train_df = _read_report(
                str(train_path), train_path.stat().st_mtime)

            c1, c2, c3 = st.columns(3)
            c1.metric("Training Samples", len(train_df))
            c2.metric("Features", len(train_df.columns) - 1)
            c3.metric(
                "Missing Values",
                int(train_df.isna().sum().sum())
            )

            with st.expander("View Training Dataset"):
                st.dataframe(
                    train_df.head(20),
                    use_container_width=True,
                    hide_index=True
                )

        st.divider()
        st.subheader("Exploratory Data Analysis")

        eda_found = display_saved_image(
            [
                FIGURES / "titanic_eda.png",
                FIGURES / "titanic_eda.png"
            ],
            "Titanic Exploratory Data Analysis"
        )

        if not eda_found:
            st.info("Titanic EDA figure not found.")
    elif section == 'Model Comparison':

        titanic_model_analysis()

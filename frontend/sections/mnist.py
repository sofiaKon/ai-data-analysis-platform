from frontend.common import *


@st.cache_resource(show_spinner="Loading MNIST model...")
def load_mnist_classifier(model_file, modified_time):
    return joblib.load(model_file)


@st.cache_data(show_spinner=False)
def load_eda_data(path, modified_time):
    with np.load(path, allow_pickle=False) as data:
        train_images = data["X_train"]
        test_images = data["X_test"]
        train_labels = data["y_train"].reshape(-1)
        test_labels = data["y_test"].reshape(-1)
    return train_images.reshape(-1, 28, 28), test_images.reshape(-1, 28, 28), train_labels, test_labels


@st.cache_data(show_spinner=False)
def read_mnist_report(path, modified_time):
    return pd.read_csv(path)


def render():
    import json
    import time
    st.header("MNIST — Handwritten Digit Classification")
    mnist_reports = REPORTS / "mnist"
    mnist_figures = mnist_reports / "figures"
    mnist_models = ROOT / "models" / "mnist" / "tuned"

    section = st.radio(
        "MNIST Navigation",
        ["Digit Prediction", "EDA", "Model Comparison"],
        horizontal=True,
        key="mnist_active_section",
        label_visibility="collapsed",
    )
    if section == "Digit Prediction":
        st.subheader("Interactive Digit Recognition")
        st.write("Draw a digit from 0 to 9 and test the trained model.")
        selected_model = st.selectbox(
            "Recognition model",
            ["Random Forest", "KNN"],
            key="mnist_prediction_model",
        )
        model_path = mnist_models / (
            "random_forest.joblib" if selected_model == "Random Forest"
            else "knn.joblib"
        )
        st.caption(
            "Random Forest is the default for faster inference. "
            "KNN achieved the highest test accuracy (97.51%)."
        )
        left, right = st.columns([1, 1], gap="large")
        with left:
            canvas = st_canvas(
                fill_color="rgba(0, 0, 0, 1)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#000000",
                width=280,
                height=280,
                drawing_mode="freedraw",
                key="mnist_canvas",
            )
            submitted = st.button("Recognize Digit", type="primary")
        with right:
            if submitted:
                if canvas.image_data is None:
                    st.warning("Please draw a digit first.")
                elif not model_path.is_file():
                    st.error(f"Trained model not found: {model_path.name}")
                else:
                    X, processed_image = preprocess_digit(canvas.image_data)
                    if X is None:
                        st.warning("Please draw a digit first.")
                    else:
                        X = np.asarray(X, dtype=np.float32).reshape(1, 784)
                        if not np.isfinite(X).all():
                            st.error("Invalid image pixel values.")
                        else:
                            if X.max() > 1.0:
                                X = X / 255.0
                            try:
                                model = load_mnist_classifier(
                                    str(model_path), model_path.stat().st_mtime)
                                start = time.perf_counter()
                                prediction = int(model.predict(X)[0])
                                latency = (time.perf_counter() - start) * 1000
                                st.success(f"Predicted Digit: {prediction}")
                                st.metric("Inference time",
                                          f"{latency:.1f} ms")
                                st.image(
                                    processed_image,
                                    caption="Processed MNIST image (28 × 28)",
                                    width=140,
                                )
                            except Exception as exc:
                                st.error(f"Prediction failed: {exc}")
        st.caption("The saved Optuna-tuned model is used without retraining.")
    elif section == "EDA":
        st.subheader("Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset Size", "70,000")
        c2.metric("Image Resolution", "28 × 28")
        c3.metric("Number of Classes", "10")
        st.caption(
            "60,000 training and 10,000 test grayscale images; 784 pixels per image.")
        st.divider()
        st.subheader("Exploratory Data Analysis")
        data_path = ROOT / "data" / "mnist" / "mnist.npz"
        if not data_path.is_file():
            st.warning(f"Dataset not found: {data_path}")
        else:
            try:
                X_train, X_test, y_train, y_test = load_eda_data(
                    str(data_path), data_path.stat().st_mtime
                )
            except (KeyError, ValueError, OSError) as exc:
                st.error(f"Cannot load MNIST dataset: {exc}")
            else:
                st.markdown("#### Class Distribution")
                counts_train = np.bincount(
                    y_train.astype(int), minlength=10)[:10]
                counts_test = np.bincount(
                    y_test.astype(int), minlength=10)[:10]
                fig, ax = plt.subplots(figsize=(10, 4))
                digits = np.arange(10)
                ax.bar(digits - 0.2, counts_train, 0.4, label="Train")
                ax.bar(digits + 0.2, counts_test, 0.4, label="Test")
                ax.set_xticks(digits)
                ax.set_xlabel("Digit")
                ax.set_ylabel("Number of images")
                ax.legend()
                ax.grid(axis="y", alpha=0.2)
                fig.tight_layout()
                display_figure(fig, width=850)
                st.caption(
                    "Class counts show how frequently each digit occurs in the training and test sets.")

                st.markdown("#### Sample Images — Digits 0–9")
                fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
                for digit, ax in enumerate(axes.flat):
                    index = np.flatnonzero(y_train == digit)[0]
                    ax.imshow(X_train[index], cmap="gray", vmin=0,
                              vmax=255 if X_train.max() > 1 else 1)
                    ax.set_title(str(digit))
                    ax.axis("off")
                fig.tight_layout()
                display_figure(fig, width=850)
                st.caption(
                    "One real training example from each digit class; handwriting varies across images.")

                st.markdown("#### Average Digit Images")
                fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
                for digit, ax in enumerate(axes.flat):
                    average_image = X_train[y_train == digit].astype(
                        np.float32).mean(axis=0)
                    ax.imshow(average_image, cmap="gray", vmin=0)
                    ax.set_title(str(digit))
                    ax.axis("off")
                fig.tight_layout()
                display_figure(fig, width=850)
                st.caption(
                    "Each image averages all training examples of that digit, highlighting typical stroke locations.")

                st.subheader("Pixel Intensity Distribution")

                pixels = X_train[:2000].reshape(-1)
                pixels = pixels.astype(np.float32)

                if pixels.max() <= 1.0:
                    pixels *= 255.0

                foreground = pixels[pixels > 0]
                background_pct = np.mean(pixels == 0) * 100
                mean_intensity = foreground.mean()

                fig, ax = plt.subplots(figsize=(9, 4.5))

                ax.hist(
                    foreground,
                    bins=20,
                    range=(1, 256),
                    weights=np.ones(len(foreground)) * 100 / len(foreground),
                    color="#4472C4",
                    edgecolor="white",
                    alpha=0.9,
                )

                ax.axvline(
                    mean_intensity,
                    color="#D65A8A",
                    linestyle="--",
                    linewidth=2,
                    label=f"Mean intensity: {mean_intensity:.1f}",
                )

                ax.set_xlabel("Pixel Intensity (1–255)")
                ax.set_ylabel("Percentage of Non-Background Pixels (%)")
                ax.set_title("Brightness Distribution of Handwritten Digits")
                ax.legend()
                ax.grid(axis="y", alpha=0.15)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                c1, c2 = st.columns(2)
                c1.metric("Average Foreground Intensity",
                          f"{mean_intensity:.1f} / 255")
                c2.metric("Background Pixels", f"{background_pct:.1f}%")

                st.caption(
                    "Black background pixels (intensity 0) are excluded from the histogram "
                    "to make the brightness distribution of handwritten strokes easier to interpret."
                )

    elif section == "Model Comparison":
        st.subheader("Model Evaluation & Optimization")
        comparison_path = mnist_reports / "optuna_comparison.csv"
        test_path = mnist_reports / "test_model_comparison.csv"
        fold_path = mnist_reports / "cv_fold_results.csv"
        params_path = mnist_reports / "optuna_hyperparameters.csv"
        benchmark_path = mnist_reports / "single_prediction_benchmark.csv"

        selected_view = st.radio(
            "Model Comparison Navigation",
            options=[
                "Overview", "Baseline vs Optuna",
                "Cross-Validation", "Model Diagnostics",
                "Hyperparameters", "Inference Speed",
            ],
            horizontal=True,
            key="mnist_comparison_section",
            label_visibility="collapsed",
        )

        def get_report(path):
            return read_mnist_report(str(path), path.stat().st_mtime) if path.is_file() else None

        if selected_view == "Overview":
            test_results = get_report(test_path)
            st.subheader("Final Evaluation — 10,000 Test Images")
            if test_results is not None and not test_results.empty:
                best = test_results.loc[test_results["F1-score"].idxmax()]
                c1, c2, c3 = st.columns(3)
                c1.metric("Best test model", str(best["Model"]))
                c2.metric("Test accuracy", f"{best['Accuracy']:.2%}")
                c3.metric("Test macro F1", f"{best['F1-score']:.4f}")
                st.dataframe(test_results.style.format({
                    "Accuracy": "{:.4f}", "Precision": "{:.4f}",
                    "Recall": "{:.4f}", "F1-score": "{:.4f}",
                    "Prediction Time (s)": "{:.3f}",
                }), use_container_width=True, hide_index=True)
                display_compact_image(
                    mnist_figures / "test_model_comparison.png", width=800)
                st.info(
                    "KNN achieved the highest test accuracy (97.51%). "
                    "Random Forest is selected for interactive recognition "
                    "because it offers faster inference with 96.74% accuracy."
                )
            else:
                st.warning(
                    "Run MNIST evaluate.py to generate test_model_comparison.csv.")

        elif selected_view == "Baseline vs Optuna":
            comparison = get_report(comparison_path)
            st.subheader("Baseline vs Optuna — Stratified 5-Fold CV")
            if comparison is not None:
                st.dataframe(comparison.round(
                    4), use_container_width=True, hide_index=True)
                chart_path = mnist_figures / "baseline_vs_optuna.png"
                display_compact_image(chart_path, width=850)
                if {"Model", "F1 Improvement"}.issubset(comparison.columns):
                    largest = comparison.loc[comparison["F1 Improvement"].idxmax(
                    )]
                    st.info(
                        f"Largest F1 improvement: {largest['Model']} "
                        f"({largest['F1 Improvement']:+.4f})."
                    )
            else:
                st.info("optuna_comparison.csv not found.")

        elif selected_view == "Cross-Validation":
            folds = get_report(fold_path)
            st.subheader("Stratified 5-Fold Cross-Validation")
            if folds is not None and not folds.empty:
                selected = st.selectbox(
                    "Model", folds["Model"].dropna().unique().tolist(),
                    key="mnist_cv_model",
                )
                selected_folds = folds[folds["Model"] == selected].copy()
                st.dataframe(selected_folds.round(
                    4), use_container_width=True, hide_index=True)
                if {"Stage", "Fold", "F1-score"}.issubset(selected_folds.columns):
                    pivot = selected_folds.pivot_table(
                        index="Fold", columns="Stage", values="F1-score"
                    ).sort_index()
                    fig, ax = plt.subplots(figsize=(9, 4.5))
                    for stage in ["Baseline", "Optuna Tuned"]:
                        if stage not in pivot.columns:
                            continue
                        values = pivot[stage].dropna()
                        ax.plot(values.index, values, marker="o",
                                linewidth=2, label=stage)
                        for fold, value in values.items():
                            ax.annotate(f"{value:.4f}", (fold, value),
                                        xytext=(0, 9 if stage ==
                                                "Optuna Tuned" else -15),
                                        textcoords="offset points", ha="center", fontsize=8)
                    scores = pivot.to_numpy(dtype=float)
                    finite = scores[np.isfinite(scores)]
                    if finite.size:
                        low, high = float(finite.min()), float(finite.max())
                        padding = max((high - low) * 0.3, 0.0015)
                        ax.set_ylim(max(0, low - padding),
                                    min(1, high + padding))
                    ax.set_xticks(pivot.index)
                    ax.set_xlabel("Validation fold")
                    ax.set_ylabel("Macro F1-score")
                    ax.set_title(f"{selected} — F1-score by fold")
                    ax.grid(alpha=0.2)
                    ax.legend()
                    fig.tight_layout()
                    display_figure(fig, width=850)
                    summary = selected_folds.groupby("Stage")["F1-score"].agg(
                        Mean="mean", Std="std"
                    ).reset_index()
                    st.dataframe(summary.style.format({"Mean": "{:.4f}", "Std": "{:.4f}"}),
                                 use_container_width=True, hide_index=True)
                    st.caption(
                        "The Y-axis is zoomed to show small fold-to-fold differences; it does not start at zero.")
            else:
                st.info("cv_fold_results.csv not found.")

        elif selected_view == "Model Diagnostics":
            st.subheader("Test Set Diagnostics")

            diagnostic_view = st.radio(
                "Diagnostic Visualization",
                options=[
                    "Confusion Matrix",
                    "Classification Report",
                    "Per-Class F1",
                    "ROC & Precision–Recall",
                ],
                horizontal=True,
                key="mnist_diagnostic_view",
                label_visibility="collapsed",
            )

            if diagnostic_view == "Confusion Matrix":
                test_results = get_report(test_path)

                names = (
                    test_results["Model"].dropna().tolist()
                    if test_results is not None and not test_results.empty
                    else [
                        "KNN",
                        "Random Forest",
                        "Logistic Regression",
                        "Linear SVM",
                        "Decision Tree",
                        "Naive Bayes",
                    ]
                )

                selected = st.selectbox(
                    "Select model",
                    names,
                    key="mnist_confusion_model",
                )

                stem = selected.lower().replace(" ", "_")
                matrix_path = (
                    mnist_reports / f"{stem}_test_confusion_matrix.npy"
                )

                if matrix_path.is_file():
                    display_confusion_matrix(
                        np.load(matrix_path),
                        f"{selected} — Test Confusion Matrix",
                    )
                    st.caption(
                        "Diagonal values represent correct predictions; "
                        "off-diagonal values represent misclassifications."
                    )
                else:
                    st.info(f"Missing confusion matrix for {selected}.")

            elif diagnostic_view == "Classification Report":
                test_results = get_report(test_path)

                names = (
                    test_results["Model"].dropna().tolist()
                    if test_results is not None and not test_results.empty
                    else [
                        "KNN",
                        "Random Forest",
                        "Logistic Regression",
                        "Linear SVM",
                        "Decision Tree",
                        "Naive Bayes",
                    ]
                )

                selected = st.selectbox(
                    "Select model",
                    names,
                    key="mnist_classification_model",
                )

                stem = selected.lower().replace(" ", "_")
                report_path = (
                    mnist_reports / f"{stem}_classification_report.csv"
                )

                if report_path.is_file():
                    report = get_report(report_path)
                    st.dataframe(
                        report.round(4),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "Precision, recall and F1-score are calculated "
                        "for each handwritten digit."
                    )
                else:
                    st.info(
                        f"Classification report not found for {selected}."
                    )

            elif diagnostic_view == "Per-Class F1":
                st.markdown("#### Per-Digit F1-score — All Models")

                chart_path = mnist_figures / "test_per_class_f1.png"

                if chart_path.is_file():
                    display_compact_image(chart_path, width=800)
                    st.caption(
                        "Comparison of F1-scores across digits 0–9 "
                        "for all six classification models."
                    )
                else:
                    st.info("Per-class F1 chart not found.")

            elif diagnostic_view == "ROC & Precision–Recall":
                st.markdown("#### ROC and Precision–Recall Comparison")

                roc_path = mnist_figures / "roc_comparison.png"
                pr_path = (
                    mnist_figures / "precision_recall_comparison.png"
                )
                metrics_path = mnist_reports / "roc_pr_metrics.csv"

                if roc_path.is_file() and pr_path.is_file():
                    left, right = st.columns(2, gap="medium")

                    with left:
                        st.markdown("**ROC Curves — All Six Models**")
                        st.image(
                            str(roc_path),
                            use_container_width=True,
                        )
                        st.caption(
                            "ROC-AUC measures how well the model "
                            "distinguishes digit classes."
                        )

                    with right:
                        st.markdown(
                            "**Precision–Recall Curves — All Six Models**"
                        )
                        st.image(
                            str(pr_path),
                            use_container_width=True,
                        )
                        st.caption(
                            "Average Precision evaluates the balance "
                            "between precision and recall."
                        )

                    if metrics_path.is_file():
                        st.markdown("#### ROC-AUC and Average Precision")

                        metrics = get_report(metrics_path)

                        if metrics is not None and not metrics.empty:
                            st.dataframe(
                                metrics.round(4),
                                use_container_width=True,
                                hide_index=True,
                            )

                    st.caption(
                        "Micro-average, one-vs-rest evaluation "
                        "across all ten digit classes."
                    )

                else:
                    st.info(
                        "ROC/PR charts have not been generated yet. "
                        "Run: python -u "
                        "backend\\ml\\mnist\\generate_roc_pr.py"
                    )

        elif selected_view == "Hyperparameters":
            hyperparams = get_report(params_path)
            st.subheader("Baseline → Optuna Search → Best Parameters")
            st.caption(
                "Optuna: 20 trials per model, 3-fold tuning on 12,000 training samples; final 5-fold CV on 60,000 samples.")
            if hyperparams is not None and not hyperparams.empty:
                selected = st.selectbox(
                    "Select model", hyperparams["Model"].tolist(),
                    key="mnist_hyperparameter_model",
                )
                record = hyperparams.loc[hyperparams["Model"]
                                         == selected].iloc[0]
                try:
                    baseline_values = json.loads(record["Baseline Parameters"])
                    search_values = json.loads(record["Search Space"])
                    best_values = json.loads(record["Best Parameters"])
                    rows = []
                    for key in dict.fromkeys([*search_values, *best_values]):
                        rows.append({
                            "Hyperparameter": key,
                            "Baseline": str(baseline_values.get(key, "Default")),
                            "Optuna Search Range": str(search_values.get(key, "Not optimized")),
                            "Best Value": str(best_values.get(key, baseline_values.get(key))),
                        })
                    st.dataframe(pd.DataFrame(rows),
                                 use_container_width=True, hide_index=True)
                    st.metric("Best tuning macro F1",
                              f"{float(record['Best Tuning F1']):.4f}")
                except (ValueError, TypeError, KeyError) as exc:
                    st.error(f"Cannot parse saved hyperparameters: {exc}")
                with st.expander("Raw optimization report — all six models"):
                    st.dataframe(
                        hyperparams, use_container_width=True, hide_index=True)
                history = mnist_figures / \
                    f"{selected.lower().replace(' ', '_')}_optuna_history.png"
                if history.is_file():
                    st.image(str(history), width=800)
            else:
                st.info("optuna_hyperparameters.csv not found.")

        elif selected_view == "Inference Speed":
            benchmark = get_report(benchmark_path)
            st.subheader("Single-Image Inference Benchmark")
            if benchmark is not None:
                st.dataframe(benchmark.round(
                    3), use_container_width=True, hide_index=True)
                if {"Model", "Median (ms)"}.issubset(benchmark.columns):
                    st.bar_chart(benchmark.set_index("Model")[["Median (ms)"]])
                st.caption(
                    "Benchmark measured individual predictions after warm-up; lower latency is better.")
            else:
                st.info("single_prediction_benchmark.csv not found.")
            st.info(
                "Deployment choice: Random Forest. It is faster for single-image "
                "predictions while sacrificing only 0.77 percentage points of test accuracy."
            )

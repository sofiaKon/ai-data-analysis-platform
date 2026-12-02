from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from backend.ml.titanic.preprocessing import FEATURES
from backend.ml.titanic.train import make_model, pipeline_for

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / 'reports' / 'titanic'
FIGURES = REPORTS / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(ROOT / 'data' / 'titanic' / 'train.csv')
    X, y = df[FEATURES], df['Survived']
    params_df = pd.read_csv(REPORTS / 'titanic_best_parameters.csv')
    params = {row['Model']: json.loads(row['Best Parameters']) for _, row in params_df.iterrows()}
    tuned = pd.read_csv(REPORTS / 'titanic_tuned_5fold.csv')
    names = tuned.sort_values('F1-Score', ascending=False)['Model'].tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    colors = plt.get_cmap('tab10').colors
    fig_roc, ax_roc = plt.subplots(figsize=(8.5, 6.2))
    fig_pr, ax_pr = plt.subplots(figsize=(8.5, 6.2))
    summary = []

    for i, name in enumerate(names):
        print(f'Evaluating {name} ({i + 1}/{len(names)})...', flush=True)
        estimator = pipeline_for(make_model(name, params[name]))
        probabilities = cross_val_predict(
            clone(estimator), X, y, cv=cv, method='predict_proba', n_jobs=1
        )[:, 1]
        fpr, tpr, _ = roc_curve(y, probabilities)
        precision, recall, _ = precision_recall_curve(y, probabilities)
        auc = roc_auc_score(y, probabilities)
        ap = average_precision_score(y, probabilities)
        ax_roc.plot(fpr, tpr, color=colors[i], linewidth=2.2,
                    label=f'{name} (AUC={auc:.3f})')
        ax_pr.plot(recall, precision, color=colors[i], linewidth=2.2,
                   label=f'{name} (AP={ap:.3f})')
        summary.append({'Model': name, 'OOF_AUROC': auc, 'OOF_AP': ap})

    ax_roc.plot([0, 1], [0, 1], '--', color='gray', linewidth=1.5, label='Random classifier')
    ax_roc.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
               title='Titanic — ROC Curves (Tuned Models, 5-Fold OOF)', xlim=(0, 1), ylim=(0, 1.02))
    ax_roc.legend(loc='lower right', fontsize=8)

    prevalence = float(y.mean())
    ax_pr.axhline(prevalence, linestyle='--', color='gray', linewidth=1.5,
                  label=f'No-skill baseline ({prevalence:.3f})')
    ax_pr.set(xlabel='Recall', ylabel='Precision',
              title='Titanic — Precision–Recall Curves (Tuned Models, 5-Fold OOF)',
              xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.legend(loc='lower left', fontsize=8)

    for fig, ax, filename in [
        (fig_roc, ax_roc, 'titanic_roc_all_models.png'),
        (fig_pr, ax_pr, 'titanic_pr_all_models.png'),
    ]:
        ax.grid(alpha=0.18)
        fig.tight_layout()
        fig.savefig(FIGURES / filename, dpi=170, bbox_inches='tight')
        plt.close(fig)
        print('Saved:', FIGURES / filename)

    result = pd.DataFrame(summary)
    result.to_csv(REPORTS / 'titanic_oof_curve_metrics.csv', index=False)
    print('\n', result.to_string(index=False))
    print('\nNote: pooled OOF AUC/AP may differ from the mean of fold metrics in tuned_5fold.csv.')


if __name__ == '__main__':
    main()

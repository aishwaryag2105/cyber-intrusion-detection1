import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(path):
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def plot_training(train_losses, val_accs):
    fig, ax1 = plt.subplots()
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="tab:blue")
    ax1.plot(train_losses, color="tab:blue", label="Train Loss")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.set_ylabel("Val Accuracy", color="tab:orange")
    ax2.plot(val_accs, color="tab:orange", label="Val Accuracy")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    fig.suptitle("Training Curve")
    fig.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "training_curve.png"))


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))


def plot_pr_curves(y_true, y_probs, class_names):
    classes = np.arange(len(class_names))
    y_bin = label_binarize(y_true, classes=classes)
    plt.figure(figsize=(9, 6))
    for i, name in enumerate(class_names):
        col = y_bin[:, i] if y_bin.ndim > 1 else y_bin
        prec, rec, _ = precision_recall_curve(col, y_probs[:, i])
        ap = auc(rec, prec)
        plt.plot(rec, prec, label=f"{name} (AP={ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (one-vs-rest)")
    plt.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "pr_curves.png"))


def plot_roc_curves(y_true, y_probs, class_names):
    classes = np.arange(len(class_names))
    y_bin = label_binarize(y_true, classes=classes)
    plt.figure(figsize=(9, 6))
    for i, name in enumerate(class_names):
        col = y_bin[:, i] if y_bin.ndim > 1 else y_bin
        fpr, tpr, _ = roc_curve(col, y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (one-vs-rest)")
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "roc_curves.png"))


# ── SHAP ──────────────────────────────────────────────────────────────────────

def plot_shap(model, X_background, X_explain, feature_names, class_names, device):
    """
    SHAP DeepExplainer for the CNN model.

    X_background : numpy (n_bg,  features) — 100-200 representative train rows
    X_explain    : numpy (n_exp, features) — rows to explain (e.g. test subset)
    feature_names: list[str] — one name per feature after VarianceThreshold
    class_names  : list[str] — one name per output class
    Returns shap_values (list of arrays) for use in plot_feature_importance.
    """
    import shap
    import torch

    model.eval()
    bg = torch.tensor(X_background, dtype=torch.float32).to(device)
    ex = torch.tensor(X_explain,    dtype=torch.float32).to(device)

    explainer   = shap.DeepExplainer(model, bg)
    shap_values = explainer.shap_values(ex)   # list[ndarray(n_exp, features)] per class

    top_n = min(20, len(feature_names))

    # ── 1. Global mean |SHAP| bar (all classes averaged) ──────────────────────
    global_imp = np.mean([np.abs(sv) for sv in shap_values], axis=0).mean(axis=0)
    top_idx    = np.argsort(global_imp)[-top_n:][::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(
        [feature_names[i] for i in top_idx[::-1]],
        global_imp[top_idx[::-1]],
        color="steelblue"
    )
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Top {top_n} Features — Global Importance (all classes)")
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "shap_global_importance.png"))

    # ── 2. Per-class SHAP bar charts ──────────────────────────────────────────
    for cls_idx, cls_name in enumerate(class_names):
        sv   = shap_values[cls_idx]
        imp  = np.abs(sv).mean(axis=0)
        tidx = np.argsort(imp)[-top_n:][::-1]

        plt.figure(figsize=(10, 6))
        plt.barh(
            [feature_names[i] for i in tidx[::-1]],
            imp[tidx[::-1]],
            color="coral"
        )
        plt.xlabel("Mean |SHAP value|")
        plt.title(f"Top {top_n} Features — Class: {cls_name}")
        plt.tight_layout()
        safe = cls_name.replace("/", "_").replace(" ", "_")
        _save(os.path.join(OUTPUT_DIR, f"shap_class_{safe}.png"))

    # ── 3. Beeswarm summary for the first class ────────────────────────────────
    plt.figure()
    shap.summary_plot(
        shap_values[0],
        features=X_explain,
        feature_names=feature_names,
        show=False,
        max_display=top_n
    )
    safe0 = class_names[0].replace("/", "_").replace(" ", "_")
    _save(os.path.join(OUTPUT_DIR, f"shap_beeswarm_{safe0}.png"))

    return shap_values


def plot_feature_importance(feature_names, shap_values, class_names):
    """
    Stacked horizontal bar chart: mean |SHAP| per feature broken down by class.
    Shows which features matter AND which classes they matter for.
    """
    top_n      = min(20, len(feature_names))
    global_imp = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    top_idx    = np.argsort(global_imp)[-top_n:]          # ascending → bottom-to-top

    n_classes  = len(shap_values)
    per_class  = np.array([np.abs(sv).mean(axis=0)[top_idx] for sv in shap_values])
    # shape: (n_classes, top_n)

    cmap    = plt.cm.get_cmap("tab20", n_classes)
    fig, ax = plt.subplots(figsize=(11, 7))
    bottoms = np.zeros(top_n)

    for cls_idx in range(n_classes):
        ax.barh(
            range(top_n),
            per_class[cls_idx],
            left=bottoms,
            color=cmap(cls_idx),
            label=class_names[cls_idx]
        )
        bottoms += per_class[cls_idx]

    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in top_idx], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Feature Importance by Class (top {top_n})")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout()
    _save(os.path.join(OUTPUT_DIR, "feature_importance_by_class.png"))

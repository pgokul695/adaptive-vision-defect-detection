"""Classical ML Baselines for Defect Sub-Classification (KNN & Linear SVM).

Serves as a sanity check against neural heads using the exact same pooled
frozen multi-scale feature representations under LOOCV.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


def run_classical_loocv(
    features_sub: np.ndarray,
    labels_sub: np.ndarray,
    features_ft: Optional[np.ndarray] = None,
    labels_ft: Optional[np.ndarray] = None,
    tta_features_sub: Optional[List[np.ndarray]] = None,
    classifier_type: str = "knn",
    k: int = 1,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute Leave-One-Out Cross-Validation using a classical scikit-learn classifier.

    Args:
        features_sub: [N_sub, D] array of pooled features for subclassifier split (25 samples).
        labels_sub: [N_sub] integer class labels (0..num_classes-1).
        features_ft: Optional [N_ft, D] array of features from finetune split (25 samples).
        labels_ft: Optional [N_ft] integer labels for finetune split.
        tta_features_sub: Optional list of N_sub arrays, each [num_views, D] for test-time augmentation.
        classifier_type: 'knn' or 'svm'.
        k: Number of neighbors if classifier_type == 'knn'.
        class_names: Optional list of class names.

    Returns:
        Dict containing accuracy, macro_f1, confusion_matrix, and classification_report.
    """
    num_samples = len(features_sub)
    num_classes = len(np.unique(labels_sub))
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    y_true: List[int] = []
    y_pred: List[int] = []

    for fold in range(num_samples):
        # 1. Partition subclassifier split: 24 train, 1 held-out test
        mask_train = np.ones(num_samples, dtype=bool)
        mask_train[fold] = False

        X_train_fold = features_sub[mask_train]
        y_train_fold = labels_sub[mask_train]

        # 2. Add finetune extra training data if provided
        if features_ft is not None and labels_ft is not None:
            X_train_fold = np.vstack([X_train_fold, features_ft])
            y_train_fold = np.concatenate([y_train_fold, labels_ft])

        # 3. Fit scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_fold)

        # 4. Initialize and fit classifier
        if classifier_type.lower() == "knn":
            clf = KNeighborsClassifier(n_neighbors=k, weights="distance")
            clf.fit(X_train_scaled, y_train_fold)
        elif classifier_type.lower() in ("svm", "linear_svm"):
            # Linear SVM with probability calibration or decision function
            clf = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
            clf.fit(X_train_scaled, y_train_fold)
        else:
            raise ValueError(f"Unknown classifier_type: '{classifier_type}'. Expected 'knn' or 'svm'.")

        # 5. Predict on held-out sample with optional TTA
        true_label = int(labels_sub[fold])
        if tta_features_sub is not None:
            # tta_features_sub[fold] is [num_views, D]
            X_val_views = scaler.transform(tta_features_sub[fold])
            if hasattr(clf, "predict_proba"):
                probs_views = clf.predict_proba(X_val_views)  # [num_views, num_classes]
                avg_probs = probs_views.mean(axis=0)
                pred_label = int(np.argmax(avg_probs))
            else:
                preds_views = clf.predict(X_val_views)
                # Majority vote
                pred_label = int(np.bincount(preds_views).argmax())
        else:
            X_val = scaler.transform(features_sub[fold:fold+1])
            pred_label = int(clf.predict(X_val)[0])

        y_true.append(true_label)
        y_pred.append(pred_label)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    overall_acc = float((y_true_arr == y_pred_arr).mean())
    conf_mat = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    macro_f1 = float(report["macro avg"]["f1-score"])

    return {
        "accuracy": overall_acc,
        "macro_f1": macro_f1,
        "confusion_matrix": conf_mat,
        "classification_report": report,
    }

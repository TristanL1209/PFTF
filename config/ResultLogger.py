import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)


class ResultLogger:
    def __init__(self, config):
        self.config = config

    def acc_reports(self, y_true, y_pred):
        names = self.config.class_names
        labels = np.arange(len(names))
        classification = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=names,
            digits=4,
            zero_division=0,
        )
        confusion = confusion_matrix(y_true, y_pred, labels=labels)
        diagonal = np.diag(confusion)
        column_sum = np.sum(confusion, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            each_accuracy = np.nan_to_num(diagonal / column_sum)
        oa = accuracy_score(y_true, y_pred) * 100
        aa = np.mean(each_accuracy) * 100
        kappa = cohen_kappa_score(y_true, y_pred) * 100
        return classification, confusion, each_accuracy * 100, oa, aa, kappa

    def save_report(self, metrics, train_time, test_time):
        output = Path(self.config.exp_data_path)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"result_{self.config.dataset_name}.txt"
        classification, confusion, each_accuracy, oa, aa, kappa = metrics
        with path.open("w", encoding="utf-8") as file:
            file.write(
                f"\nTimestamp: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
            )
            file.write(f"Dataset: {self.config.dataset_name}\n")
            file.write(f"Patch size: {self.config.patch_size}\n")
            file.write(f"PCA dimensions: {self.config.pca_components}\n")
            file.write(f"Training time: {train_time:.3f}s\n")
            file.write(f"Test time: {test_time:.3f}s\n")
            file.write(f"OA: {oa:.4f}%\nAA: {aa:.4f}%\nKappa: {kappa:.4f}%\n")
            file.write(f"Each class accuracy: {each_accuracy}\n")
            file.write(f"Classification report:\n{classification}\n")
            file.write(f"Confusion matrix:\n{confusion}\n")
        return path

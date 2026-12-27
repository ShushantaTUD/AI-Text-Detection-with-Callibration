import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix

def add_confusion_matrix_multilabel_per_epoch(all_labels, all_preds, epoch, aggregate_confusion_matrices=[]):
    """
    This function takes a list of dictionaries 
    including confusion-matrix-related metrics per combinations of class numbers and epochs
    and appends a new dictionary to the list of dictionaries including
        - the epoch number and class_num 
        - and confusion-matrix-related metrics
    and returns a list of dictionaries as output  
    """
    confusion_matrix_multilabel = multilabel_confusion_matrix(all_labels, all_preds)
    for class_num, confusion_matrix in enumerate(confusion_matrix_multilabel):
        tn, fp, fn, tp = confusion_matrix.ravel()
        aggregate_confusion_matrices.append({
            "Epoch": epoch,
            "Class": class_num,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0
        })

    return aggregate_confusion_matrices # list of dictionaries


# confusion_matrix_per_epoch_class = []

# for epoch in range(num_epochs):

#     mcm = multilabel_confusion_matrix(all_labels, all_preds)
    
#     for class_num, matrix in enumerate(mcm):
#         tn, fp, fn, tp = matrix.ravel()
        
#         confusion_matrix_per_class.append({
#             "Epoch": epoch,
#             "Class": class_num,
#             "TP": tp, "TN": tn, "FP": fp, "FN": fn,
#             "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0
#         })

# confusion_matrix_per_epoch_class = []
# for epoch in range(num_epochs):
#     # ...
#     confusion_matrix_per_epoch_class = add_confusion_matrix_multilabel_per_epoch(all_labels, all_preds, aggregate_data=confusion_matrix_per_epoch_class, epoch)


# df_confusion_matrix_per_epoch_class = pd.DataFrame(confusion_matrix_per_epoch_class)
# confusion_matrices_csv_path = os.path.join(folder_path, "NoAugment_confusion_matrix_per_epoch_class.csv")
# df_confusion_matrix_per_epoch_class.to_csv(confusion_matrices_csv_path, index=False)


# df_confusion_matrix_per_epoch_class = pd.DataFrame(confusion_matrix_per_epoch_class)
# confusion_matrices_csv_path = os.path.join(folder_path, "WithAugment_confusion_matrix_per_epoch_class.csv")
# df_confusion_matrix_per_epoch_class.to_csv(confusion_matrices_csv_path, index=False)

def calculate_aurc(labels, probs):
    # AURC (Area Under the Risk-Coverage Curve)
    # Manual calculation or use torch_uncertainty.metrics.classification.AURC
    # Risk = 1 if wrong, 0 if right
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    risks = (preds != labels).astype(float)
    
    # Sort by confidence (descending)
    idx = np.argsort(confidences)[::-1]
    sorted_risks = risks[idx]
    
    # Calculate cumulative mean risk at each coverage point
    coverage = np.arange(1, len(labels) + 1) / len(labels)
    cumulative_risk = np.cumsum(sorted_risks) / np.arange(1, len(labels) + 1)
    
    # Area under the curve
    return np.trapz(cumulative_risk, coverage)
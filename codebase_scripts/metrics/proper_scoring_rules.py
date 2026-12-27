import numpy as np

def compute_brier_score(probabilities, labels):
    # If labels are 1D (indices), convert them to one-hot encoding
    if labels.ndim == 1:
        n_classes= probabilities.shape[1]
        labels = np.eye(n_classes)[labels]
    return (np.sum((probabilities - labels)**2, axis=1)).mean()


def compute_nll(probabilities, labels, eps=1e-15):
    """
    This is tested for one class sigmoid activation function with BCEWithLogitsLoss as the loss function.

    The following NLL implementation adds adds a small value, 1e-15 to the probability,
    in case the probability element in the probabilities vector is zero, to prevent a run-time error.

    Tested code:
    # dict_metrics_dev["NLL"] = nll   # to be computed
    # eps = 1e-15 # small value to prevent zero inputs to logarithm
    # all_probs_nonzero = torch.clamp(all_probs, min=eps)
    # nll_val = torch.nn.functional.nll_loss(all_probs_nonzero,all_labels.view(-1))
    # print(f"nll_val : {nll_val}")
    """
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    labels = np.asarray(labels, dtype=np.int32)
    
    # Take the log of the whole clipped array first, then pull the target indices
    log_probs = np.log(probabilities)
    return -np.mean(log_probs[np.arange(len(labels)), labels])


def compute_proper_scoring_rules(probabilities, labels, metrics_to_compute=None, eps=1e-15):
    """
    Computes various proper scoring rules (Brier Score, NLL) based on 
    predicted probabilities and ground truth labels.

    Args:
        probabilities (array_like): Predicted class probabilities of shape (N, C).
        labels (array_like): Ground truth labels of shape (N,) or (N, C) for one-hot.
        metrics_to_compute (list[str]): List of metric names to calculate ("Brier", "NLL").
        eps (float): Small value to prevent zero inputs to logarithm in NLL. Defaults to 1e-15.

    Returns:
        dict: A dictionary mapping metric names to their calculated results.
    """
    if metrics_to_compute is None:
        return {}

    # Standardize inputs to NumPy arrays up front to avoid repeating cast logic
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    
    metrics_dict = {}

    # Dispatch map to bypass redundant if-else branches and allow clean scaling
    metric_map = {
        "Brier": lambda: compute_brier_score(probabilities, labels),
        "NLL": lambda: compute_nll(probabilities, labels, eps=eps)
    }

    for metric in metrics_to_compute:
        try:
            if metric in metric_map:
                metrics_dict[metric] = metric_map[metric]()
        except Exception as e:
            print(f"Error computing metric '{metric}': {e}")
            
    return metrics_dict
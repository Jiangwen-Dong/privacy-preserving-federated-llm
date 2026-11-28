"""Metrics for a multiclass confusion matrix."""


def macro_f1(confusion):
    correct = confusion.diagonal(dim1=-2, dim2=-1)
    denominator = confusion.sum(dim=-2) + confusion.sum(dim=-1)
    return (2 * correct / denominator.clamp_min(1)).mean(dim=-1)


def classification_scores(confusion):
    support = confusion.sum().item()
    correct = confusion.diag()
    return {
        "accuracy": correct.sum().item() / support,
        "macro_f1": macro_f1(confusion).item(),
        "eval_examples": support,
    }

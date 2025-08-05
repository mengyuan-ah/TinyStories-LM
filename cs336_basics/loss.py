import torch.nn as nn
import torch


def cross_entropy_loss(preds: torch.Tensor, targets: torch.Tensor):
    """
    preds dim: (batch_like_dims vocab_size)
    targets dim: (batch_like_dims)
    """
    vocab_size = preds.shape[-1]
    max_score = torch.max(preds, dim=-1, keepdim=True).values
    preds -= max_score
    # targets_one_hot shape: (batch_like_dims, vocab_size) with 1 based on vocab_size idx
    targets_one_hot = nn.functional.one_hot(targets, num_classes=vocab_size)
    # use log-sum-exp trick to avoid overlfow.
    # returns sample loss in batch.
    loss_per_sample = - (preds * targets_one_hot).sum(dim=-1) + torch.log(torch.sum(torch.exp(preds), dim=-1))
    return torch.mean(loss_per_sample)
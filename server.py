from typing import Sequence

import torch
from torch import Tensor

from affinity import PersonalizedAffinity
from model import VirtualClassHead


def shared_parameters(model):
    """Identify shared trainable tensors by module role, including nested decoder scales."""
    private = set()
    keys = set()
    for module in model.modules():
        if isinstance(module, PersonalizedAffinity):
            private.update(module.query.parameters())
            private.update(module.matrix.parameters())
            keys.update(module.key.parameters())
        elif isinstance(module, VirtualClassHead):
            private.add(module.real_weight)

    shared = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
              if p.requires_grad and p not in private}
    key_names = {name for name, p in model.named_parameters() if p in keys}
    return shared, key_names


@torch.no_grad()
def update_shared_key(key: Tensor, site_key_updates: Sequence[Tensor]) -> Tensor:
    """Subtract the equal-site mean of key decrements, measured from the common key.

    A single SGD decrement is its scaled gradient. For a local Adam epoch,
    use the actual parameter change (initial minus final).
    """
    if not site_key_updates:
        raise ValueError("At least one site update is required.")
    for update in site_key_updates:
        if update.shape != key.shape or update.device != key.device or update.dtype != key.dtype:
            raise ValueError("Each site update must match the shared key.")
    return key - torch.stack(tuple(site_key_updates)).mean(dim=0)


@torch.no_grad()
def aggregate_updates(shared, key_names, updates, sample_counts):
    """Average affinity-key updates uniformly and backbone updates by site size."""
    if not sample_counts or len(updates) != len(sample_counts):
        raise ValueError("Supply one sample count per participating site.")
    total_samples = sum(sample_counts)
    next_shared = {}
    for name, start in shared.items():
        if name in key_names:
            next_shared[name] = update_shared_key(start, [update[name] for update in updates])
        else:
            mean_update = torch.zeros_like(start)
            for count, update in zip(sample_counts, updates):
                mean_update.add_(update[name], alpha=count / total_samples)
            next_shared[name] = start - mean_update
    return next_shared

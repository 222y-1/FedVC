from copy import deepcopy

import torch

from loss import segmentation_loss


class Client:
    def __init__(self, initial_model, loader, sample_count):
        if sample_count <= 0:
            raise ValueError("Each participating site must have training samples.")
        self.model = deepcopy(initial_model).cpu()
        self.loader = loader
        self.sample_count = sample_count

    @torch.no_grad()
    def receive(self, shared):
        parameters = dict(self.model.named_parameters())
        for name, value in shared.items():
            parameters[name].copy_(value)

    def train_one_epoch(self, shared, device, lr):
        self.receive(shared)
        self.model.to(device).train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        batches = 0
        for image, target, *_ in self.loader:
            optimizer.zero_grad()
            real, virtual = self.model(image.to(device))
            loss = segmentation_loss(real, virtual, target.to(device))
            loss.backward()
            optimizer.step()
            batches += 1
        if batches == 0:
            raise ValueError("A participating site's loader yielded no training batches.")

        self.model.cpu()
        parameters = dict(self.model.named_parameters())
        return {name: start - parameters[name].detach() for name, start in shared.items()}

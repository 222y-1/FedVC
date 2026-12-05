import argparse
from importlib import import_module
from pathlib import Path

import torch
from torch import nn

from client import Client
from model import FedVCUNet
from server import aggregate_updates, shared_parameters


def train_federated(initial_model: nn.Module, sites, rounds=200, lr=1e-3, device="cpu"):
    """Train from a common model returning (real_logits, virtual_logits).

    Each site supplies (re-iterable training loader, number of training images).
    The returned clients hold personalized models after the final broadcast.
    """
    clients = [Client(initial_model, loader, count) for loader, count in sites]
    if not clients or rounds < 1:
        raise ValueError("Supply at least one client and one communication round.")
    shared, key_names = shared_parameters(initial_model)
    sample_counts = [client.sample_count for client in clients]

    for round_index in range(rounds):
        updates = [client.train_one_epoch(shared, device, lr) for client in clients]
        shared = aggregate_updates(shared, key_names, updates, sample_counts)
        print(f"Round {round_index + 1}/{rounds} complete", flush=True)

    for client in clients:
        client.receive(shared)
    return clients


def main():
    parser = argparse.ArgumentParser(description="Federated training with virtual classes")
    parser.add_argument("--data-module", required=True,
                        help="Custom module exporting build_sites(batch_size).")
    parser.add_argument("--classes", required=True, type=int, help="Real classes, including background.")
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    sites = list(import_module(args.data_module).build_sites(batch_size=args.batch_size))
    if not sites:
        parser.error("build_sites must return at least one training site.")
    model = FedVCUNet(args.classes, virtual_classes=args.classes * len(sites),
                      in_channels=args.in_channels)
    clients = train_federated(model, sites, args.rounds, args.lr, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, client in enumerate(clients):
        torch.save(client.model.state_dict(), args.output / f"client_{i}.pt")


if __name__ == "__main__":
    main()

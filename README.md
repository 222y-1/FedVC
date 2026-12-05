# FedVC

This is the core code for *Personalized Federated Medical Image Segmentation via Virtual Classes*.

![Figure 2. Overview of the virtual classes and personalized affinity aggregation framework.](figures/overview.png)

## Installation

Tested with Python 3.9.

```bash
conda create -n fedvc python=3.9
conda activate fedvc
python -m pip install -r requirements.txt
```

## Training

```bash
python train.py
```

## Files

| File | Purpose |
| --- | --- |
| [train.py](train.py) | Training entry point and communication rounds |
| [client.py](client.py) | Local training at one site |
| [server.py](server.py) | Shared parameter selection and aggregation |
| [model.py](model.py) | U-Net and virtual class head |
| [affinity.py](affinity.py) | Personalized decoder–encoder affinity |
| [loss.py](loss.py) | Dice and real/virtual cross-entropy losses |

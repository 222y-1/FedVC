from torch import Tensor, nn
from torch.nn import functional as F


class PersonalizedAffinity(nn.Module):
    def __init__(self, decoder_channels: int, encoder_channels: int, affinity_channels: int):
        super().__init__()
        self.query = nn.Conv2d(decoder_channels, affinity_channels, 1, bias=False)
        self.key = nn.Conv2d(encoder_channels, affinity_channels, 1, bias=False)
        self.matrix = nn.Conv2d(affinity_channels, 1, 1, bias=False)

    def forward(self, decoder: Tensor, encoder: Tensor) -> Tensor:
        """Inputs are the upsampled decoder feature and the aligned encoder skip."""
        if decoder.ndim != 4 or encoder.ndim != 4:
            raise ValueError("Expected BCHW feature maps.")
        if decoder.size(0) != encoder.size(0) or decoder.shape[2:] != encoder.shape[2:]:
            raise ValueError("Align the batch and spatial dimensions before projection.")
        query = self.query(decoder)
        key = self.key(encoder)
        matrix = self.matrix(F.relu(query + key))
        return query * matrix

import torch
import torch.nn as nn
from coupling import AffineCoupling
from bounded import bounded_transform, inverse_bounded_transform
from glow import GlowMixing

class RealNVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCoupling(),
            AffineCoupling(),
            AffineCoupling()
        ])
        self.mixing_layers = nn.ModuleList([
            GlowMixing(4),
            GlowMixing(4)
        ])

    def forward(self, x):
        total_log_det = x.new_zeros(x.shape[0])
        for i, layer in enumerate(self.layers):
            x, log_det = layer(x)
            total_log_det = log_det + total_log_det
            if i < (len(self.layers) - 1):
                x, vector_ld = self.mixing_layers[i](x)
                total_log_det = total_log_det + vector_ld
        x, more_log_det = bounded_transform(x)
        total_log_det = more_log_det + total_log_det
        return x, total_log_det

    def inverse(self, y):
        y, total_inverse_log_det = inverse_bounded_transform(y)
        for i, layer in enumerate(reversed(self.layers)):
            y, inverse_log_det = layer.inverse(y)
            total_inverse_log_det = inverse_log_det + total_inverse_log_det
            if i < (len(self.layers) - 1):
                y, inv_vector_ld = self.mixing_layers[-1 - i].inverse(y)
                total_inverse_log_det = total_inverse_log_det + inv_vector_ld
        return y, total_inverse_log_det
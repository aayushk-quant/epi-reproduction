import torch.nn as nn
from coupling import AffineCoupling
from shared_coupling import SharedAffineCoupling
from bounded import bounded_transform, inverse_bounded_transform
from glow import GlowMixing
from post_affine import PostAffine

class RealNVP(nn.Module):
    def __init__(self, shared=True, num_layers=3):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be >= 1')
        if shared:
            layer = SharedAffineCoupling
        else:
            layer = AffineCoupling
        self.layers = nn.ModuleList([layer() for _ in range(num_layers)])
        self.mixing_layers = nn.ModuleList([GlowMixing(4) for _ in range(num_layers - 1)])
        self.post_affine_layer = PostAffine(4)

    def forward(self, x):
        total_log_det = x.new_zeros(x.shape[0])
        for i, layer in enumerate(self.layers):
            x, log_det = layer(x)
            total_log_det = log_det + total_log_det
            if i < (len(self.layers) - 1):
                x, vector_ld = self.mixing_layers[i](x)
                total_log_det = total_log_det + vector_ld
        x, affine_log_det = self.post_affine_layer(x)
        x, bounded_log_det = bounded_transform(x)
        total_log_det = total_log_det + affine_log_det + bounded_log_det
        return x, total_log_det

    def inverse(self, y):
        y, total_inverse_log_det = inverse_bounded_transform(y)
        y, pa_inverse_log_det = self.post_affine_layer.inverse(y)
        total_inverse_log_det = total_inverse_log_det + pa_inverse_log_det
        for i, layer in enumerate(reversed(self.layers)):
            y, inverse_log_det = layer.inverse(y)
            total_inverse_log_det = inverse_log_det + total_inverse_log_det
            if i < (len(self.layers) - 1):
                y, inv_vector_ld = self.mixing_layers[-1 - i].inverse(y)
                total_inverse_log_det = total_inverse_log_det + inv_vector_ld
        return y, total_inverse_log_det

if __name__ == "__main__":
    import torch

    torch.manual_seed(42)

    for shared in [True, False]:
        for n in [1, 3, 5]:
            print(f"\n--- Shared={shared}, Layers={n} ---")

            model = RealNVP(shared=shared, num_layers=n).double()
            x = torch.randn(100, 4, dtype=torch.float64)

            with torch.no_grad():
                model.post_affine_layer.log_scale.normal_(0, 0.2)
                model.post_affine_layer.shift.normal_(0, 0.2)

            y, log_det = model(x)
            x_rec, inverse_log_det = model.inverse(y)

            expected = (2904 if shared else 5604) * n + 36 * (n - 1) + 8
            actual = sum(p.numel() for p in model.parameters())

            print("Parameters:", actual)
            print("Parameter count:", actual == expected)
            print("Mixing layers:", len(model.mixing_layers) == n - 1)
            print("Bounded support:", (y.abs() < 10).all().item())
            print("Reconstruction:", torch.allclose(x, x_rec, atol=1e-8))
            print("Log-det cancellation:",
                  torch.allclose(log_det, -inverse_log_det, atol=1e-8))

            J = torch.autograd.functional.jacobian(
                lambda v: model(v.unsqueeze(0))[0].squeeze(0),
                x[0]
            )

            _, numerical_log_det = torch.linalg.slogdet(J)

            print("Jacobian agreement:",
                  torch.allclose(log_det[0], numerical_log_det, atol=1e-8))

            loss = y.square().mean() + log_det.mean()
            loss.backward()

            print("Finite gradients:", all(
                p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in model.parameters()
            ))
from torch import nn
import torch

class PostAffine(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.log_scale = nn.Parameter(torch.zeros(d))
        self.shift = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        y = torch.exp(self.log_scale) * x + self.shift
        log_det = torch.sum(self.log_scale, dim=0)
        vector_ld = log_det.expand(x.shape[0])
        return y, vector_ld

    def inverse(self, y):
        x = (y - self.shift) / torch.exp(self.log_scale)
        inv_log_det = -torch.sum(self.log_scale, dim=0)
        vector_ild = inv_log_det.expand(y.shape[0])
        return x, vector_ild

if __name__ == "__main__":
    torch.manual_seed(42)

    model = PostAffine(4).double()
    x = torch.randn(1000, 4, dtype=torch.float64)

    y, log_det = model(x)

    print("--- Initialisation ---")
    print("Identity:", torch.equal(x, y))
    print("Zero log-det:", (log_det == 0).all().item())

    # Perturb parameters to test a non-identity transformation
    with torch.no_grad():
        model.log_scale.normal_()
        model.shift.normal_()

    y, log_det = model(x)
    x_rec, inverse_log_det = model.inverse(y)

    print("\n--- Mathematical validation ---")
    print("Output shape:", y.shape == x.shape)
    print("Log-det shape:", log_det.shape == (1000,))
    print("Reconstruction:", torch.allclose(x, x_rec, atol=1e-10))
    print("Log-det cancellation:",
          torch.allclose(log_det, -inverse_log_det, atol=1e-10))

    J = torch.autograd.functional.jacobian(
        lambda v: model(v.unsqueeze(0))[0].squeeze(0),
        x[0]
    )

    _, numerical_log_det = torch.linalg.slogdet(J)

    print("Jacobian agreement:",
          torch.allclose(log_det[0], numerical_log_det, atol=1e-10))

    print("\n--- Gradient validation ---")
    loss = y.square().mean() + log_det.mean()
    loss.backward()

    for name, p in model.named_parameters():
        print(name, torch.isfinite(p.grad).all().item())

    print("Parameters:", sum(p.numel() for p in model.parameters()))
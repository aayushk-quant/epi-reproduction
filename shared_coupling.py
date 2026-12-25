import torch
import torch.nn as nn

def build_network():
    network = nn.Sequential(
    nn.Linear(2, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 4)
    )
    return network

class SharedAffineCoupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = build_network()

    def forward(self, x):
        x1 = x[:, :2]
        x2 = x[:, 2:]
        outputs = self.network(x1)
        s, t = outputs[:, :2], outputs[:, 2:]
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], dim=1)
        log_det = torch.sum(s, dim=1)
        return y, log_det

    def inverse(self, y):
        yr1 = y[:, :2]
        yr2 = y[:, 2:]
        outputs = self.network(yr1)
        s, t = outputs[:, :2], outputs[:, 2:]
        x2r = (yr2 - (t)) * torch.exp(-s)
        x = torch.cat([yr1, x2r], dim=1)
        inverse_log_det = torch.sum(-s, dim=1)
        return x, inverse_log_det

if __name__ == "__main__":
    torch.manual_seed(42)

    model = SharedAffineCoupling().double()
    x = torch.randn(1000, 4, dtype=torch.float64)

    y, log_det = model(x)
    x_rec, inverse_log_det = model.inverse(y)

    print("--- Shape validation ---")
    print("Output shape:", y.shape == x.shape)
    print("Log-det shape:", log_det.shape == (1000,))

    print("\n--- Mathematical validation ---")
    print("Unchanged first half:", torch.equal(x[:, :2], y[:, :2]))
    print("Reconstruction:", torch.allclose(x, x_rec, atol=1e-10))
    print("Log-det cancellation:",
          torch.allclose(log_det, -inverse_log_det, atol=1e-10))
    print("Maximum reconstruction error:",
          (x - x_rec).abs().max().item())

    print("\n--- Jacobian validation ---")
    sample = x[0]

    J = torch.autograd.functional.jacobian(
        lambda v: model(v.unsqueeze(0))[0].squeeze(0),
        sample
    )

    _, numerical_log_det = torch.linalg.slogdet(J)

    print("Analytical log-det:", log_det[0].item())
    print("Numerical log-det:", numerical_log_det.item())
    print("Agreement:",
          torch.allclose(log_det[0], numerical_log_det, atol=1e-10))

    print("\n--- Gradient validation ---")
    loss = y.square().mean() + log_det.mean()
    loss.backward()

    for name, p in model.named_parameters():
        print(name, p.grad is not None and torch.isfinite(p.grad).all().item())

    print("\n--- Parameter validation ---")
    total = sum(p.numel() for p in model.parameters())
    print("Trainable parameters:", total)
    print("Expected count:", total == 2904)
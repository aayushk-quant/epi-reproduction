import torch
import torch.nn as nn

x = torch.tensor([
    [1., 2., 3., 4.],
    [5., 6., 7., 8.],
    [9., 10., 11., 12.]
])

def build_network():
    network = nn.Sequential(
    nn.Linear(2, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 2)
    )
    return network

class AffineCoupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_network = build_network()
        self.translation_net = build_network()

    def forward(self, x):
        x1 = x[:, :2]
        x2 = x[:, 2:]
        s = self.scale_network(x1)
        t = self.translation_net(x1)
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], dim=1)
        log_det = torch.sum(s, dim=1)
        return y, log_det

    def inverse(self, y):
        yr1 = y[:, :2]
        yr2 = y[:, 2:]
        s = self.scale_network(yr1)
        t = self.translation_net(yr1)
        x2r = (yr2 - (t)) * torch.exp(-s)
        x = torch.cat([yr1, x2r], dim=1)
        inverse_log_det = torch.sum(-s, dim=1)
        return x, inverse_log_det

coupling = AffineCoupling()

y, log_det = coupling(x)
x_rec, inverse_log_det = coupling.inverse(y)

loss = y.sum() + log_det.sum()
loss.backward()
import torch
import torch.nn.functional as F
import math

def bounded_transform(y):
    z = torch.tanh(y) * 10
    log_det = torch.sum(math.log(10) + 2*(math.log(2) - y - F.softplus(-2 * y)), dim=1)
    return z, log_det

y = torch.tensor([
    [-2., -1., 1., 2.],
    [-100., -1., 1., 100.]
])

z, log_det = bounded_transform(y)


def inverse_bounded_transform(z):
    y = torch.arctanh((z / 10))
    _, log_det = bounded_transform(y)
    inverse_log_det = -log_det
    return y, inverse_log_det


y = torch.tensor([
    [-2., -1., 1., 2.],
    [-100., -1., 1., 100.]
], requires_grad=True)

z, log_det = bounded_transform(y)

loss = log_det.sum()
loss.backward()

print(y.grad)
print(torch.isfinite(y.grad).all().item())
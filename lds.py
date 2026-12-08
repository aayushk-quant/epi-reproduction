import torch

z = torch.tensor([
    [1., 0., 0., 3.],
    [0., -2., 2., 0.],
    [-1., -2., 2., -1.],
    [-2., 0., 0., -3.]
])

def primary_eigenvalues(z):
    trace = z[:, 0] + z[:, 3]
    det = z[:, 0] * z[:, 3] - z[:, 1] * z[:, 2]
    discriminant = trace ** 2 - 4 * det
    safe_discriminant = torch.where(
    discriminant == 0,
    1.,
    torch.abs(discriminant)
    )
    root = torch.where(discriminant == 0, 0, safe_discriminant ** 0.5)
    is_real = discriminant >= 0
    alpha = torch.where(is_real, 0.5 * (trace + root), trace * 0.5)
    is_imaginary = discriminant < 0
    beta = torch.where(is_imaginary, 0.5 * root, 0)
    return alpha, beta

def emergent_properties(z):
    alpha, beta = primary_eigenvalues(z)
    alpha_sq = alpha ** 2
    beta_adj = (beta - 2 * torch.pi) ** 2
    test_statistics = torch.stack([alpha, beta, alpha_sq, beta_adj], dim = 1)
    return test_statistics


def mean_emergent_properties(z):
    test_statistics = emergent_properties(z)
    mean = torch.mean(test_statistics, dim=0)
    return mean


target = torch.tensor([
    0, 2 * torch.pi, 0.25 ** 2, (torch.pi / 5) ** 2
])

def constraint_residual(z, target):
    mean = mean_emergent_properties(z)
    r_theta = mean - target
    return r_theta

z.requires_grad_(True)
z.grad = None

r_theta = constraint_residual(z, target)
loss = r_theta.sum()
loss.backward()

print(z.grad)
import torch
from realnvp import RealNVP
from entropy import estimate_entropy
from lds import constraint_residual

def linear_penalty(lam, residual):
    linear_pen = torch.sum((lam * residual), dim = 0)
    return linear_pen

def quadratic_penalty(c, residual):
    quadratic_pen = (c * 0.5) * torch.sum(residual ** 2, dim=0)
    return quadratic_pen

def augmented_lagrangian(entropy, lam, c, residual):
    aug_lag = -entropy + linear_penalty(lam, residual) + quadratic_penalty(c, residual)
    return aug_lag

def batch_residuals(z, target):
    batch_split = z.shape[0] // 2
    z1, z2= z[:batch_split], z[batch_split:]
    residual_1, residual_2 = constraint_residual(z1, target), constraint_residual(z2, target)
    return residual_1, residual_2

def split_batch_penalty(c, residual_1, residual_2):
    resid_2_detach = torch.detach(residual_2)
    split_batch_pen = c * torch.sum((residual_1 * resid_2_detach), dim = 0)
    return split_batch_pen

def unbiased_augmented_lagrangian(
    entropy, lam, c, residual, residual_1, residual_2
):
    ub_aug_lag = -entropy + linear_penalty(lam, residual) + split_batch_penalty(c, residual_1, residual_2)
    return ub_aug_lag

if __name__ == "__main__":
    model = RealNVP()
    x = torch.randn(1000, 4)
    z, log_det = model(x)

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ])

    lam = torch.ones(4)
    c = 10.

    entropy_est = estimate_entropy(log_det, x.shape[1])
    constraint_res = constraint_residual(z, target)
    residual_1, residual_2 = batch_residuals(z, target)
    ub_aug_lag = unbiased_augmented_lagrangian(entropy_est, lam, c, constraint_res, residual_1, residual_2)
    ub_aug_lag.backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            print('ts is not working lil buck')
        elif torch.isfinite(p.grad).all().item():
            print(f'{name} is finite noice work buckeroo')
        else:
            print('nope not today bucko')
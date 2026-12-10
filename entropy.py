import torch
import math

def base_log_prob(x):
    log_prob_x = -((x.shape[1]) / 2) * math.log(2 * torch.pi) - (0.5 * torch.sum(x ** 2, dim=1))
    return log_prob_x

def estimate_entropy(log_det, d):
    entropy_est = (d / 2) * math.log(2 * torch.pi * math.e) + 1 / log_det.shape[0] * torch.sum(log_det, dim = 0)
    return entropy_est

def transformed_log_prob(x, log_det): #RADON-NIKODYM HAHHAHA
    log_q_z = base_log_prob(x) - log_det
    return log_q_z

def monte_carlo_experiment(x, log_det, N): #showing convergence of 2 different estimators using WLLN
    if x is None and log_det is not None or log_det is None and x is not None:
        raise ValueError('x or log_det must both be none or neither none!')
    sims = []
    list_of_diffs = []
    for i in range(N):
        sims.append(10 ** (i+2))
    if x is None and log_det is None:
        for num in sims:
            x = torch.randn(num, 4)
            log_det = torch.randn(num)
            H1 = estimate_entropy(log_det, x.shape[1])
            H2 = -torch.mean(transformed_log_prob(x, log_det))
            abs_diff = abs(H2 - H1)
            list_of_diffs.append(abs_diff)
    elif x.shape[0] != log_det.shape[0]:
        raise ValueError('x and log_det must have the same amount of samples!')
    elif x.shape[0] < (10 ** (N + 1)):
        raise ValueError('we cannot have less samples than simulations!')
    else:
        for num in sims:
                H1 = estimate_entropy(log_det[:num], x.shape[1])
                H2 = -torch.mean(transformed_log_prob(x[:num], log_det[:num]))
                abs_diff = abs(H2 - H1)
                list_of_diffs.append(abs_diff)
    return list_of_diffs


if __name__ == "__main__":
    from realnvp import RealNVP

    model = RealNVP()
    x = torch.randn(10000, 4)
    z, log_det = model(x)
    print(monte_carlo_experiment(x, log_det, 3))
    loss = -estimate_entropy(log_det, z.shape[1])
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            print('ts is not working lil buck')
        elif torch.isfinite(p.grad).all().item():
            print(f'{name} is finite')
        else:
            print('nope not today bucko')

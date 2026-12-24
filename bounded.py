import torch
import torch.nn.functional as F
import math

def bounded_transform(y):
    z = torch.tanh(y) * 10
    log_det = torch.sum(math.log(10) + 2*(math.log(2) - y - F.softplus(-2 * y)), dim=1)
    return z, log_det

def inverse_bounded_transform(z):
    y = torch.arctanh((z / 10))
    _, log_det = bounded_transform(y)
    inverse_log_det = -log_det
    return y, inverse_log_det
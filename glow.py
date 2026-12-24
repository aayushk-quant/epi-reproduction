import torch
import torch.nn as nn

def initialise_orthogonal_matrix(d):
    A = torch.randn(d, d)
    Q, R = torch.linalg.qr(A)
    return Q

def initialise_lu(d):
    Q = initialise_orthogonal_matrix(d)
    P, L, U = torch.linalg.lu(Q)
    return P, L, U

def initialise_diagonal(U):
    diag = torch.diag(U)
    signs = torch.sign(diag)
    log_abs_diag = torch.log(torch.abs(diag))
    return signs, log_abs_diag

def initialise_triangular(L, U):
    L_strict = torch.tril(L, diagonal=-1)
    U_strict = torch.triu(U, diagonal=1)
    return L_strict, U_strict

class GlowMixing(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        P, L, U = initialise_lu(d)
        I = torch.eye(d)
        signs, log_abs_diag = initialise_diagonal(U)
        L_s, U_s = initialise_triangular(L, U)
        self.L_s = nn.Parameter(L_s)
        self.U_s = nn.Parameter(U_s)
        self.register_buffer('signs', signs)
        self.log_abs_diag= nn.Parameter(log_abs_diag)
        self.register_buffer('P', P)
        self.register_buffer('I', I)

    def weight_matrix(self):
        L = torch.tril(self.L_s, -1) + self.I
        U = torch.triu(self.U_s, 1) + torch.diag(torch.exp(self.log_abs_diag) * self.signs)
        W = self.P @ L @ U
        return W

    def forward(self, x):
        W = self.weight_matrix()
        y = x @ W.T
        log_det = torch.sum(self.log_abs_diag)
        vector_ld = log_det.expand(x.shape[0])
        return y, vector_ld

    def inverse(self, y):
        W = self.weight_matrix()
        W_inv = torch.linalg.inv(W.T)
        x = y @ W_inv
        log_det = -torch.sum(self.log_abs_diag)
        vector_inv_ld = log_det.expand(y.shape[0])
        return x, vector_inv_ld


if __name__ == "__main__":
    torch.manual_seed(42)

    model = GlowMixing(4)
    x = torch.randn(1000, 4)

    def test_inverse():
        y, log_det = model(x)
        x_rec, inv_log_det = model.inverse(y)

        print("Reconstruction:", torch.allclose(
            x, x_rec, atol=1e-6
        ))

        print("Log-det cancellation:", torch.allclose(
            log_det + inv_log_det,
            torch.zeros_like(log_det),
            atol=1e-6
        ))

        print("Maximum reconstruction error:",
              torch.max(torch.abs(x - x_rec)).item())

    print("--- At initialisation ---")
    test_inverse()

    # Perturb the trainable parameters
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))

    print("\n--- After parameter perturbation ---")

    W = model.weight_matrix()

    print("Still orthogonal:", torch.allclose(
        W.T @ W, torch.eye(4), atol=1e-6
    ))

    test_inverse()
import torch
from entropy import estimate_entropy

def initialisation_loss(z, log_det, sigma):
    entropy = estimate_entropy(log_det, z.shape[1])
    l2_norm = (0.5 * (sigma ** -2)) * torch.mean(torch.sum(z ** 2, dim = 1), dim = 0)
    loss = -entropy + l2_norm
    return loss

def initialise_flow(model, sigma, iterations=1000, batch_size=512, lr=1e-3):
    optimiser = torch.optim.Adam(model.parameters(), lr)
    loss_tracker = []
    for _ in range(iterations):
        optimiser.zero_grad()
        x = torch.randn(batch_size, 4, dtype=torch.float64)
        z, log_det = model(x)
        loss = initialisation_loss(z, log_det, sigma)
        loss.backward()
        loss_tracker.append(loss.item())
        optimiser.step()
    return loss_tracker, optimiser

if __name__ == "__main__":
    from realnvp import RealNVP
    import math

    torch.manual_seed(42)

    model = RealNVP().double()
    sigma = 2.
    iterations = 1000

    x_test = torch.randn(10000, 4, dtype=torch.float64)

    # Before training
    with torch.no_grad():
        z, log_det = model(x_test)
        initial_loss = initialisation_loss(z, log_det, sigma)

        print("--- Before training ---")
        print("Loss:", initial_loss.item())
        print("Mean:", z.mean(dim=0))
        print("Standard deviation:", z.std(dim=0))
        print("Covariance:")
        print(torch.cov(z.T))

    # Training
    loss_tracker, optimiser = initialise_flow(
        model,
        sigma=sigma,
        iterations=iterations,
        batch_size=512,
        lr=1e-3
    )

    # Training progress
    print("\n--- Training progress ---")

    for i in range(0, iterations, 100):
        print(f"Iteration {i+1}: {loss_tracker[i]:.6f}")

    print(f"Iteration {iterations}: {loss_tracker[-1]:.6f}")

    # After training
    with torch.no_grad():
        z, log_det = model(x_test)
        final_loss = initialisation_loss(z, log_det, sigma)

        print("\n--- After training ---")
        print("Loss:", final_loss.item())
        print("Mean:", z.mean(dim=0))
        print("Standard deviation:", z.std(dim=0))
        print("Covariance:")
        print(torch.cov(z.T))

    # Validation
    print("\n--- Validation ---")
    print("Loss decreased:", final_loss.item() < initial_loss.item())
    print("All losses finite:", all(math.isfinite(l) for l in loss_tracker))
    print("Outputs finite:", torch.isfinite(z).all().item())
    print("Bounded support:", (torch.abs(z) < 10).all().item())

    passed = 0

    for name, p in model.named_parameters():
        if p.grad is not None and torch.isfinite(p.grad).all().item():
            passed += 1
        else:
            print("Failed:", name)

    print("Final gradient tests passed:",
          passed, "/", len(list(model.parameters())))
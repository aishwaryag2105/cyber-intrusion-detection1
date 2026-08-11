import numpy as np
import torch

def generate(G, n, z_dim, device):
    z = torch.randn(n, z_dim).to(device)
    return G(z).detach().cpu().numpy()


def post_process(fake, real):
    fake = np.clip(fake, real.min(axis=0), real.max(axis=0))
    fake += np.random.normal(0, 0.01, fake.shape)
    unique = np.unique(fake, axis=0)
    if len(unique) > len(fake) * 0.8:
        fake = unique
    return fake

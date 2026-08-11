import torch

def gradient_penalty(D, real, fake, device):
    alpha = torch.rand(real.size(0), 1).to(device).expand_as(real)
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    out = D(interpolates)
    gradients = torch.autograd.grad(
        outputs=out, inputs=interpolates,
        grad_outputs=torch.ones_like(out),
        create_graph=True
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def train_gan(G, D, real, device, z_dim=64, epochs=80, critic_steps=7):
    g_opt = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    d_opt = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))

    for _ in range(epochs):
        for _ in range(critic_steps):
            z = torch.randn(len(real), z_dim).to(device)
            fake = G(z).detach()
            gp = gradient_penalty(D, real, fake, device)
            loss_d = -(torch.mean(D(real)) - torch.mean(D(fake))) + 10 * gp
            d_opt.zero_grad()
            loss_d.backward()
            d_opt.step()

        z = torch.randn(len(real), z_dim).to(device)
        fake = G(z)
        loss_g = -torch.mean(D(fake))
        g_opt.zero_grad()
        loss_g.backward()
        g_opt.step()

    return G

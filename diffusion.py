# diffusion.py
import math, torch

def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999)

class DiffusionScheduler:
    """
    v-pred parameterization:
    x_t = c0 * x0 + c1 * eps
    v   = c0 * eps - c1 * x0
    """
    def __init__(self, timesteps=1000, prediction_type="v"):
        assert prediction_type in ["v","eps"]
        self.T = timesteps
        self.prediction_type = prediction_type
        betas = cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)  # [T]
        self.registered = False

    def to(self, device):
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.registered = True
        return self

    def add_noise(self, x0, noise, t):
        c0 = self.alphas_cumprod[t].sqrt().view(-1,1,1,1)
        c1 = (1 - self.alphas_cumprod[t]).sqrt().view(-1,1,1,1)
        return c0 * x0 + c1 * noise

    def target_from(self, x0, noise, t):
        c0 = self.alphas_cumprod[t].sqrt().view(-1,1,1,1)
        c1 = (1 - self.alphas_cumprod[t]).sqrt().view(-1,1,1,1)
        if self.prediction_type == "v":
            return c0 * noise - c1 * x0
        else:
            return noise

    def preds_to_eps_x0(self, model_out, x_t, t):
        c0 = self.alphas_cumprod[t].sqrt().view(-1,1,1,1)
        c1 = (1 - self.alphas_cumprod[t]).sqrt().view(-1,1,1,1)
        if self.prediction_type == "v":
            v = model_out
            eps = c0 * v + c1 * x_t
            x0  = (x_t - c1 * eps) / (c0 + 1e-8)
        else:
            eps = model_out
            x0  = (x_t - c1 * eps) / (c0 + 1e-8)
        return eps, x0.clamp(0,1)

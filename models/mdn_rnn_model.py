import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 32
ACTION_DIM = 1
HIDDEN_SIZE = 256
NUM_GAUSSIANS = 5
LOG_SIGMA_MIN = -7.0
LOG_SIGMA_MAX = 2.0


class MDNRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(LATENT_DIM + ACTION_DIM, HIDDEN_SIZE, num_layers=1, batch_first=True)
        self.mdn = nn.Linear(HIDDEN_SIZE, NUM_GAUSSIANS * (1 + 2 * LATENT_DIM))

    def forward(self, z, actions, hidden=None):
        batch_size, seq_len = z.shape[0], z.shape[1]
        actions = actions.to(z.dtype).reshape(batch_size, seq_len, ACTION_DIM)
        output, hidden = self.lstm(torch.cat([z, actions], dim=-1), hidden)
        params = self.mdn(output)
        logits, mu, log_sigma = torch.split(
            params, [NUM_GAUSSIANS, NUM_GAUSSIANS * LATENT_DIM, NUM_GAUSSIANS * LATENT_DIM], dim=-1
        )
        log_pi = F.log_softmax(logits, dim=-1)
        mu = mu.reshape(batch_size, seq_len, NUM_GAUSSIANS, LATENT_DIM)
        log_sigma = log_sigma.reshape(batch_size, seq_len, NUM_GAUSSIANS, LATENT_DIM)
        sigma = torch.exp(log_sigma.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX))
        return log_pi, mu, sigma, hidden

    def sample(self, pi, mu, sigma, temperature):
        if temperature == 0:
            rows = torch.arange(mu.shape[0], device=mu.device)
            return mu[rows, pi.argmax(dim=-1)]
        weights = F.softmax(pi / temperature, dim=-1)
        sigma = sigma * temperature ** 0.5
        component = torch.multinomial(weights, 1).squeeze(-1)
        rows = torch.arange(mu.shape[0], device=mu.device)
        mu_k = mu[rows, component]
        sigma_k = sigma[rows, component]
        return mu_k + sigma_k * torch.randn_like(mu_k)

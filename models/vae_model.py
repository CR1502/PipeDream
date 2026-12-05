import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 32
IMAGE_CHANNELS = 3
ENCODER_CHANNELS = (32, 64, 128, 256)
KERNEL_SIZE = 4
STRIDE = 2
PADDING = 1
FEATURE_MAP_SIZE = 4
FLAT_DIM = ENCODER_CHANNELS[-1] * FEATURE_MAP_SIZE * FEATURE_MAP_SIZE


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim

        encoder_layers = []
        in_channels = IMAGE_CHANNELS
        for out_channels in ENCODER_CHANNELS:
            encoder_layers.append(nn.Conv2d(in_channels, out_channels, KERNEL_SIZE, STRIDE, PADDING))
            encoder_layers.append(nn.ReLU())
            in_channels = out_channels
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(FLAT_DIM, latent_dim)
        self.fc_logvar = nn.Linear(FLAT_DIM, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, FLAT_DIM)
        decoder_channels = list(reversed(ENCODER_CHANNELS)) + [IMAGE_CHANNELS]
        decoder_layers = []
        for index in range(len(decoder_channels) - 1):
            decoder_layers.append(
                nn.ConvTranspose2d(decoder_channels[index], decoder_channels[index + 1], KERNEL_SIZE, STRIDE, PADDING)
            )
            if index < len(decoder_channels) - 2:
                decoder_layers.append(nn.ReLU())
        decoder_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        features = self.encoder(x).flatten(start_dim=1)
        return self.fc_mu(features), self.fc_logvar(features)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + std * epsilon

    def decode(self, z):
        features = F.relu(self.fc_decode(z))
        features = features.view(-1, ENCODER_CHANNELS[-1], FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        return self.decoder(features)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(reconstruction, target, mu, logvar, kl_weight=1.0):
    batch_size = target.size(0)
    reconstruction_loss = F.mse_loss(reconstruction, target, reduction="sum") / batch_size
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = reconstruction_loss + kl_weight * kl_loss
    return total_loss, reconstruction_loss, kl_loss

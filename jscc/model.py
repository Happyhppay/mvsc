"""Simple JSCC encoder-channel-decoder model (template).
Provides a basic conv encoder and decoder and a differentiable AWGN channel layer for end-to-end training.
"""
import torch
import torch.nn as nn


class AWGNChannel(nn.Module):
    def __init__(self, snr_db=10.0):
        super().__init__()
        self.snr_db = snr_db

    def forward(self, x):
        if not self.training:
            return x
        # x assumed to be in range [-1,1]
        snr_linear = 10 ** (self.snr_db / 10.0)
        power = x.pow(2).mean()
        noise_var = power / snr_linear
        noise = x.new_empty(x.size()).normal_(0, noise_var.sqrt())
        return x + noise


class SimpleEncoder(nn.Module):
    def __init__(self, in_ch=3, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, latent_dim, 1)
        )

    def forward(self, x):
        return self.net(x)


class SimpleDecoder(nn.Module):
    def __init__(self, out_ch=3, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, out_ch, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)


class JSCCModel(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, latent_dim=128, snr_db=10.0):
        super().__init__()
        self.encoder = SimpleEncoder(in_ch=in_ch, latent_dim=latent_dim)
        self.channel = AWGNChannel(snr_db=snr_db)
        self.decoder = SimpleDecoder(out_ch=out_ch, latent_dim=latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        z_chan = self.channel(z)
        x_hat = self.decoder(z_chan)
        return x_hat

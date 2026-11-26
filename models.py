import torch
import torch.nn as nn

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2470, 0.2435, 0.2616)

class Normalize(nn.Module):
    """Inputs are always [0,1] images; normalisation lives inside the model."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(CIFAR_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class MLP(nn.Module):
    # hidden=(192,192) -> 629,002 params, matched to CNN below
    def __init__(self, hidden=(192, 192), dropout=0.0):
        super().__init__()
        layers = [Normalize(), nn.Flatten()]
        d = 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    # 3 conv blocks + 2 fc layers -> 616,458 params (within 2% of the MLP)
    def __init__(self, fc_hidden=160):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2)]
        self.features = nn.Sequential(Normalize(), *block(3, 32), *block(32, 64), *block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, fc_hidden), nn.ReLU(),
                                  nn.Linear(fc_hidden, 10))

    def forward(self, x):
        return self.head(self.features(x))


class ConvAE(nn.Module):
    """Same conv encoder/decoder for every AE, only the bottleneck width changes."""
    def __init__(self, bottleneck=128):
        super().__init__()
        self.bottleneck = bottleneck
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   nn.ReLU(),   # 16x16
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  nn.ReLU(),   # 8x8
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),   # 4x4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 128 * 4 * 4), nn.ReLU(),
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))

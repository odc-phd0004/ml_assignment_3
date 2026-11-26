import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split

roll_no = "P26CS0004"
device = "cuda" if torch.cuda.is_available() else "cpu"
out_dir = "./outputs"
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
seed = int("".join([ch for ch in roll_no if ch.isdigit()])) % (2 ** 32)
num_epochs = 40
learning_rates = [1e-3, 3e-4]
weight_decay = {"mlp": 0.0, "mlp_reg": 5e-4, "cnn": 0.0}

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def out_path(*parts):
    path = os.path.join(out_dir, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path

def save_json(obj, *parts):
    with open(out_path(*parts), "w") as f:
        json.dump(obj, f, indent=2)

train_set = torchvision.datasets.CIFAR10("./data", train=True, download=True)
test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True)
x_all = torch.from_numpy(train_set.data).permute(0, 3, 1, 2).contiguous()
y_all = torch.tensor(train_set.targets, dtype=torch.long)
x_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).contiguous()
y_test = torch.tensor(test_set.targets, dtype=torch.long)

split_file = out_path("split", "split_seed" + str(seed) + ".npz")
if os.path.exists(split_file):
    s = np.load(split_file)
    train_idx = s["train_idx"]
    val_idx = s["val_idx"]
else:
    train_idx, val_idx = train_test_split(np.arange(len(y_all)), test_size=5000, stratify=y_all.numpy(), random_state=seed)
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    np.savez(split_file, train_idx=train_idx, val_idx=val_idx, seed=seed, roll=roll_no)

x_train = x_all[train_idx]
y_train = y_all[train_idx]

x_val = x_all[val_idx]
y_val = y_all[val_idx]

x_train, y_train = x_train.to(device), y_train.to(device)
x_val, y_val = x_val.to(device), y_val.to(device)
x_test, y_test = x_test.to(device), y_test.to(device)


def to_float(x):
    return x.float() / 255.0

def count_params(model):
    return sum([p.numel() for p in model.parameters() if p.requires_grad])

class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class MLP(nn.Module):
    def __init__(self, hidden=(192, 192), dropout=0.0):
        super().__init__()
        layers = [Normalize(), nn.Flatten()]
        d = 3 * 32 * 32
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, fc_hidden=160):
        super().__init__()
        self.features = nn.Sequential(Normalize(),
                                      nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, fc_hidden), nn.ReLU(), nn.Linear(fc_hidden, 10))

    def forward(self, x):
        return self.head(self.features(x))

class AutoEncoder(nn.Module):
    def __init__(self, bottleneck=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.Flatten(), nn.Linear(128 * 4 * 4, bottleneck))
        self.decoder = nn.Sequential(nn.Linear(bottleneck, 128 * 4 * 4), nn.ReLU(), nn.Unflatten(1, (128, 4, 4)),
                                     nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid())

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def make_model(name):
    if name == "mlp":
        return MLP((192, 192), 0.0)
    if name == "mlp_reg":
        return MLP((192, 192), 0.5)
    if name == "cnn":
        return CNN()


def get_loss_acc(model, x, y):
    model.eval()
    total_loss = 0.0
    right = 0
    with torch.no_grad():
        for i in range(0, len(y), 1000):
            xb = x[i:i + 1000]
            yb = y[i:i + 1000]
            if xb.dtype == torch.uint8:
                xb = to_float(xb)
            out = model(xb)
            total_loss += F.cross_entropy(out, yb, reduction="sum").item()
            right += (out.argmax(1) == yb).sum().item()
    return total_loss / len(y), right / len(y)


def get_probs(model, x):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            xb = x[i:i + 1000]
            if xb.dtype == torch.uint8:
                xb = to_float(xb)
            probs.append(F.softmax(model(xb), dim=1))
    return torch.cat(probs)


def encode(model, x):
    model.eval()
    codes = []
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            codes.append(model.encode(to_float(x[i:i + 1000])))
    return torch.cat(codes).cpu().numpy()


def train_model(model, x_tr, y_tr, x_va, y_va, lr, wd, epochs, tag):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = -1
    best_state = None
    best_ep = -1
    for e in range(epochs):
        model.train()
        t0 = time.time()
        order = torch.randperm(len(x_tr)).to(device)
        for i in range(0, len(x_tr), 128):
            b = order[i:i + 128]
            loss = F.cross_entropy(model(to_float(x_tr[b])), y_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        tl, ta = get_loss_acc(model, x_tr, y_tr)
        vl, va = get_loss_acc(model, x_va, y_va)
        hist["train_loss"].append(tl)
        hist["train_acc"].append(ta)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if va > best_acc:
            best_acc = va
            best_ep = e
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(tag, "epoch", e + 1, "/", epochs, "train %.3f/%.4f" % (tl, ta), "val %.3f/%.4f" % (vl, va), "%.1fs" % (time.time() - t0))
    model.load_state_dict(best_state)
    hist["best_epoch"] = best_ep + 1
    hist["best_val_acc"] = best_acc
    return model, hist


def save_ckpt(name, model, info):
    torch.save({"state": model.state_dict(), "lr": info["lr"], "info": info}, out_path("ckpt", name + ".pt"))


def load_ckpt(name, model):
    path = out_path("ckpt", name + ".pt")
    if not os.path.exists(path):
        print("could not find", path, "- run the earlier script first")
        sys.exit()
    blob = torch.load(path, map_location=device)
    model.load_state_dict(blob["state"])
    return model.to(device), blob["info"]

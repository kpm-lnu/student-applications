import numpy as np
import torch
from torch import nn


class CourseworkByteCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=9, padding=4), nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.1),
            nn.Conv1d(24, 48, kernel_size=7, padding=3), nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.25),
            nn.Conv1d(48, 96, kernel_size=5, padding=2), nn.BatchNorm1d(96), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.35),
            nn.AdaptiveAvgPool1d(4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(96 * 4, 64), nn.ReLU(), nn.Dropout(0.60),
                                        nn.Linear(64, num_classes))

    @staticmethod
    def prepare(x):
        return torch.from_numpy(np.asarray(x, dtype=np.float32) / 255.0).unsqueeze(1)

    def forward(self, x):
        return self.classifier(self.features(x))


def _block(cin, cout, k, pool):
    layers = [nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class EmbByteCNN(nn.Module):
    def __init__(self, num_classes=2, emb=16, ch=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(256, emb)
        ks, cin, blocks = (9, 7, 5, 3), emb, []
        for i, (c, k) in enumerate(zip(ch, ks)):
            blocks.append(_block(cin, c, k, pool=i < len(ch) - 1))
            cin = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * cin, 64), nn.ReLU(), nn.Linear(64, num_classes))

    @staticmethod
    def prepare(x):
        return torch.from_numpy(np.asarray(x, dtype=np.int64))

    def forward(self, x):
        h = self.features(self.emb(x).transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


class DilatedBitCNN(nn.Module):
    def __init__(self, num_classes=2, order="lsb", ch=32, dilations=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                 stem_kernel=8, dropout=0.3):
        super().__init__()
        self.bitorder = "little" if order == "lsb" else "big"
        self.stem = nn.Sequential(nn.Conv1d(1, ch, stem_kernel, padding="same"), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(ch, ch, 3, dilation=d, padding=d),
                                                  nn.BatchNorm1d(ch), nn.ReLU()) for d in dilations)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * ch, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def prepare(self, x):
        bits = np.unpackbits(np.asarray(x, dtype=np.uint8), axis=1, bitorder=self.bitorder)
        return torch.from_numpy(bits.astype(np.float32) * 2 - 1).unsqueeze(1)

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = h + b(h)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


MODELS = {"bytecnn_cw": lambda: CourseworkByteCNN(), "bytecnn_emb": lambda: EmbByteCNN(),
          "bitcnn_lsb": lambda: DilatedBitCNN(order="lsb"), "bitcnn_msb": lambda: DilatedBitCNN(order="msb")}


DEFAULTS = {
    "bytecnn_cw": dict(lr=2e-4, weight_decay=2e-3, batch=32, label_smoothing=0.02, byte_noise=0.005,
                       max_epochs=20, patience=8),
    "bytecnn_emb": dict(lr=1e-3, weight_decay=1e-2, batch=64, label_smoothing=0.0, byte_noise=0.0,
                        max_epochs=20, patience=4),
    "bitcnn_lsb": dict(lr=1e-3, weight_decay=1e-2, batch=32, label_smoothing=0.0, byte_noise=0.0,
                       max_epochs=15, patience=3),
    "bitcnn_msb": dict(lr=1e-3, weight_decay=1e-2, batch=32, label_smoothing=0.0, byte_noise=0.0,
                       max_epochs=15, patience=3),
}

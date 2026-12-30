import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from .conv_net import ConvNet
from .feature_builder import YCOLS
from .loss_builder import make_criterion
from .mag_dataset import MagDataset
from .snapshot_trainer import train_model_snapshot

TIME_STEPS = 96
SEEDS = [2, 3, 5, 7, 11, 13, 17]
POWERS = [1.5, 2.4, 2.5]
N_FILTERS = 7
DROPOUT = 0.1
LEARNING_RATE = 0.001
BATCH_SIZE = 256
NUM_WORKERS = 8
NUM_CYCLES = 1
NUM_EPOCHS_PER_CYCLE = 6


def set_seed(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


def train_ensemble(
        train: pd.DataFrame,
        val: pd.DataFrame,
        xcols: list[str],
        seed: int | None = None
    ) -> tuple[list[ConvNet], StandardScaler]:

    set_seed()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    train_x = scaler.fit_transform(train[xcols])
    val_x = scaler.transform(val[xcols])

    datasets = {"train": MagDataset(train_x, train[YCOLS], TIME_STEPS),
                "val": MagDataset(val_x, val[YCOLS], TIME_STEPS)}
    dataloaders = {"train": torch.utils.data.DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True,
                                                        num_workers=NUM_WORKERS),
                   "val": torch.utils.data.DataLoader(datasets["val"], batch_size=BATCH_SIZE, shuffle=False,
                                                      num_workers=NUM_WORKERS)}
    dataset_sizes = {x: len(datasets[x]) for x in ["train", "val"]}
    metric = nn.MSELoss()
    ensemble = []

    for s in SEEDS:
        for pwr in POWERS:
            set_seed(s if seed is None else seed * 100 + s)
            model = ConvNet(len(xcols), N_FILTERS, 2, DROPOUT)
            model = model.to(device)
            criterion = make_criterion(pwr)
            model_w_arr = train_model_snapshot(model, criterion, metric, LEARNING_RATE, dataloaders,
                                               dataset_sizes, device, num_cycles=NUM_CYCLES,
                                               num_epochs_per_cycle=NUM_EPOCHS_PER_CYCLE)
            model.load_state_dict(model_w_arr[0])
            model = model.cpu()
            model.eval()
            ensemble.append(model)

    return ensemble, scaler

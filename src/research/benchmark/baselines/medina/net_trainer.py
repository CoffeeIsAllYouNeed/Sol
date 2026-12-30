import copy
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from .deep_net import SimpleDeepNet

TARGET = ["t0", "t1"]
BATCH_SIZE = 512
DEVICE = "cpu"
MODEL_SEED = 2021
FIT_SEED = 2020
AVERAGED_EPOCHS = 5


def average_model_weights(model_parameters):
    new_parameters = OrderedDict()
    n_models = len(model_parameters)
    for param_dict in model_parameters:
        for key, tensor in param_dict.items():
            if key in new_parameters:
                new_parameters[key] += tensor / n_models
            else:
                new_parameters[key] = tensor / n_models
    return new_parameters


def to_tensor(
        data: pd.DataFrame,
        columns: list[str]
    ) -> torch.Tensor:

    return torch.from_numpy(np.asarray(data.loc[:, columns].to_numpy())).to(device=DEVICE)


def train_net(
        train_data: pd.DataFrame,
        features: list[str],
        experiment: dict,
        seed: int | None = None
    ) -> SimpleDeepNet:

    torch.manual_seed(MODEL_SEED if seed is None else seed)
    y_limit = (train_data["t0"].agg(("max", "min")) * 1.2).to_list() if experiment["use_sigmoid"] else None

    model = SimpleDeepNet(in_features=len(features), out_features=len(TARGET), y_limit=y_limit,
                          **experiment["parameters"]).to(device=DEVICE)
    optimizer = optim.Adam(model.parameters(), **experiment["optimizer"])
    train_dl = DataLoader(TensorDataset(to_tensor(train_data, features), to_tensor(train_data, TARGET)),
                          batch_size=BATCH_SIZE, shuffle=True)

    torch.manual_seed(FIT_SEED if seed is None else seed)
    model_params = {}

    for epoch in range(experiment["epochs"]):
        model.train()
        for batch_features, batch_target in train_dl:
            output = model(features=batch_features, target=batch_target)
            output["loss"].backward()
            optimizer.step()
            optimizer.zero_grad()
        model_params[epoch] = copy.deepcopy(model.state_dict())

    top_models = np.arange(experiment["epochs"])[-AVERAGED_EPOCHS:]
    model.load_state_dict(average_model_weights([model_params[e] for e in top_models]))
    model.eval()
    return model


def predict_net(
        model: SimpleDeepNet,
        data: pd.DataFrame,
        features: list[str]
    ) -> np.ndarray:

    model.eval()
    loader = DataLoader(TensorDataset(to_tensor(data, features)), batch_size=BATCH_SIZE, shuffle=False)

    with torch.no_grad():
        return torch.cat([model(features=batch)["prediction"] for (batch,) in loader]).numpy()

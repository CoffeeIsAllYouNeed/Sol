NET_OPTIMIZER = {"lr": 0.01, "weight_decay": 0.00005}

EXPERIMENTS = {
    "neuronet_100": {
        "instance": "simple_deep_net",
        "parameters": {"neurons": 100, "use_batch_norm": True, "dropout": 0.15, "n_layers": 2},
        "optimizer": NET_OPTIMIZER,
        "epochs": 15,
        "use_sigmoid": True,
        "fi_threshold": 0.0,
    },
    "sigmoid_neuronet": {
        "instance": "simple_deep_net",
        "parameters": {"neurons": 50, "use_batch_norm": True, "dropout": 0.15, "n_layers": 2},
        "optimizer": NET_OPTIMIZER,
        "epochs": 15,
        "use_sigmoid": True,
        "fi_threshold": 0.0,
    },
    "lgbm_1200": {
        "instance": "LGBM",
        "parameters": {"n_estimators": 1200, "learning_rate": 0.01, "colsample_bytree": 0.7,
                       "random_state": 2020, "reg_alpha": 0.05, "subsample": 0.2, "subsample_freq": 1},
        "fi_threshold": 100.0,
    },
}

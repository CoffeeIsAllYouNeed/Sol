import torch
from torch import nn
from torch.nn.init import kaiming_normal_


class Linear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, norm_gain=0., mode="fan_in"):
        super().__init__(in_features=in_features, out_features=out_features, bias=bias)
        kaiming_normal_(self.weight.data, mode=mode, a=norm_gain)
        if bias:
            self.bias.data.zero_()


class SimpleDeepNet(nn.Module):
    def __init__(self, in_features=310, out_features=1, neurons=25, n_layers=1, use_batch_norm=False,
                 dropout=0., y_limit=None):
        super().__init__()
        self.use_range = y_limit is not None
        if self.use_range:
            self.range = y_limit[1] - y_limit[0]
            self.range_bias = y_limit[0]
        self.loss_func = nn.MSELoss()
        layers = [Linear(in_features, neurons)]
        for n in range(n_layers):
            layers.append(nn.ReLU())
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(neurons))
            if dropout > 0.:
                layers.append(nn.Dropout(dropout))
            if n < n_layers - 1:
                layers.append(Linear(neurons, neurons))
        layers.append(Linear(neurons, out_features))
        self.model = nn.Sequential(*layers)

    def forward(self, features, target=None):
        prediction = self.model(features)
        if self.use_range:
            prediction = torch.sigmoid(prediction)
            prediction = prediction * self.range + self.range_bias
        output = {"prediction": prediction}
        if target is not None:
            loss = self.loss_func(prediction, target)
            output["loss"] = loss
        return output

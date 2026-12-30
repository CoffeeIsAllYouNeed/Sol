import torch


class MagDataset(torch.utils.data.Dataset):
    def __init__(self, X, Y, time_steps):
        self.X = X
        self.Y = Y
        self.time_steps = time_steps

    def __len__(self):
        return self.X.shape[0] - self.time_steps

    def __getitem__(self, idx):
        x = self.X[idx: idx + self.time_steps]
        x[:, -1] = x[-1:, -1]
        x = torch.FloatTensor(x.transpose(1, 0))
        y = torch.FloatTensor(self.Y.iloc[idx + self.time_steps - 1].values.flatten())
        return x, y

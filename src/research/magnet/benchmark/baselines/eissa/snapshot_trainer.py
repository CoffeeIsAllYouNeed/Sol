import copy
import time

import numpy as np
import torch
import torch.optim as optim
from torch.optim import lr_scheduler


def train_model_snapshot(model, criterion, metric, lr, dataloaders, dataset_sizes, device, num_cycles,
                         num_epochs_per_cycle, printing=True):
    since = time.time()
    best_loss = 1000000.0
    model_w_arr = []
    for cycle in range(num_cycles):
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, num_epochs_per_cycle * len(dataloaders["train"]))
        for epoch in range(num_epochs_per_cycle):
            if printing:
                print("Cycle {}: Epoch {}/{}".format(cycle, epoch, num_epochs_per_cycle - 1))
                print("-" * 10)
            for phase in ["train", "val"]:
                if phase == "train":
                    model.train()
                else:
                    model.eval()
                running_loss = 0.0
                for inputs, targets in dataloaders[phase]:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    optimizer.zero_grad()
                    with torch.set_grad_enabled(phase == "train"):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                        metric_loss = metric(outputs, targets)
                        if phase == "train":
                            loss.backward()
                            optimizer.step()
                            scheduler.step()
                    running_loss += metric_loss.item() * inputs.size(0)
                epoch_loss = np.sqrt(running_loss / dataset_sizes[phase])
                if printing:
                    print("{} Loss: {:.4f}".format(phase, epoch_loss))
                if phase == "val" and epoch_loss < best_loss:
                    best_loss = epoch_loss
            if printing:
                print("lr", scheduler.get_last_lr()[0])
                print()
        model_w_arr.append(copy.deepcopy(model.state_dict()))
    time_elapsed = time.time() - since
    if printing:
        print("Training complete in {:.0f}m {:.0f}s".format(time_elapsed // 60, time_elapsed % 60))
    return model_w_arr

import pandas as pd

from .compat import import_pyplot
from .sklearn import Sol


def plot_disturbance(
        model: Sol,
        X: pd.DataFrame,
        ax=None
    ):

    plt = import_pyplot()
    if ax is None:
        _, ax = plt.subplots()

    ax.plot(model.predict_disturbance(X), label="$D(t)$")
    ax.axhline(model.params_["d_th"], color="black", linestyle="--", label="$D_{\\mathrm{th}}$")
    ax.set_xlabel("Hour")
    ax.set_ylabel("$D(t)$")
    ax.legend(frameon=False)

    return ax

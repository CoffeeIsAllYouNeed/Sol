from pathlib import Path
import pandas as pd


def load_x_y(
        x_path: str | Path,
        y_path: str | Path
    ) -> tuple[pd.DataFrame, pd.Series]: 
    '''
       x: Solar wind values
       y: Dst values
    '''
    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    return x,y

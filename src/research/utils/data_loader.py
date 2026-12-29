from pathlib import Path
import pandas as pd 
import os 


def load_data(
        file_path: str | Path
    ) -> pd.Dataframe:

    file_name, file_extension = os.path.splitext(file_path)
    
    if file_extension == ".lst":
        data = pd.read_fwf(file_path, header=None)
        data = data.to_csv(filename+".csv",index=False)
    else: 
        data = pd.read_csv(file_path)

    return data 

        

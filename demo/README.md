# Demo data

`demo/data` holds a small sample of the data, so the notebooks run without the full download.

- MagNet: the first 30 days of `train_a` (public) and `test_a` (private).
- OMNI: hourly data for 2021 and 2022.

## Full data

| Data | Source | Put in |
| --- | --- | --- |
| MagNet public | [Zenodo](https://zenodo.org/record/8197443/files/public.zip?download=1) or [NOAA](https://ngdc.noaa.gov/geomag/data/geomag/magnet/public.zip) | `data/magnet/public` |
| MagNet private | [Zenodo](https://zenodo.org/record/8197443/files/private.zip?download=1) or [NOAA](https://ngdc.noaa.gov/geomag/data/geomag/magnet/private.zip) | `data/magnet/private` |
| OMNI hourly | [OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html): year, day, hour, B, Bx, By, Bz (GSM), speed, Dst | `data/omni` |

## Make the sample

```
python demo/sample_maker.py data demo/data
```

import glob
import os

import pandas as pd
from tqdm import tqdm


class SpectraLoader:
    """Φορτώνει όλα τα φάσματα από τον φάκελο του dataset σε ένα DataFrame."""

    SKIPROWS = 7  # κενή γραμμή + 4 metadata + 2 header

    def __init__(self, dataset_dir=os.path.join(".", "dataset"), pattern="**/*.txt"):
        self.dataset_dir = dataset_dir
        self.paths = glob.glob(os.path.join(dataset_dir, pattern))
        self.spectra = None  # γεμίζει όταν καλέσεις load()

    @staticmethod
    def spectrum_name(measurement_path):
        parts = os.path.splitext(os.path.basename(measurement_path))[0].split("_")
        return "_".join([parts[1], parts[0], parts[-1]])

    def read_wavelengths(self):
        return pd.read_csv(
            self.paths[0],
            sep=";",
            skiprows=self.SKIPROWS,
            header=None,
            names=["Wavelength (nm)"],
            usecols=[0],
        )

    def read_sample(self, measurement_path):
        return pd.read_csv(
            measurement_path,
            sep=";",
            skiprows=self.SKIPROWS,
            header=None,
            names=[self.spectrum_name(measurement_path)],
            usecols=[1],
        )

    def load(self, limit=None):
        paths = self.paths[:limit]
        intensities = [self.read_sample(p) for p in tqdm(paths)]
        spectra = pd.concat([self.read_wavelengths(), *intensities], axis=1)
        self.spectra = spectra.set_index("Wavelength (nm)").T
        self.spectra.insert(0, "target", self.spectra.index.str.split("_").str[0])  # "elato_0002a_01" -> "elato"
        return self.spectra

    def export_spectra(self, output_path=os.path.join(".", "dataset.parquet")):
        if self.spectra is None:
            raise ValueError("Spectra not loaded. Call load() first.")
        self.spectra.rename(columns=str).to_parquet(output_path)
import pandas as pd

from dataset_loader.spectra_loader import SpectraLoader
from dataset_loader.split import split_by_sample
from utils.feat_eng import feature_selection

def main():
    importer = SpectraLoader()
    spectra = importer.load()
    print(f"Loaded {spectra.shape[0]} spectra with {spectra.shape[1]} wavelengths each.")
    importer.export_spectra()
    print(f"Spectra exported to 'dataset.parquet', with size: {spectra.memory_usage(index=False).sum() / (1024**2):.2f} Mb.")

    train, test = split_by_sample(spectra)
    print(f"Train: {len(train)} spectra | Test: {len(test)} spectra")

    features = pd.Series(spectra.columns.drop("target"))
    em_sigs = [400, 600, 800]  # Example emission signatures
    n_pixels = 3

    selector = feature_selection(em_sigs, features, n_pixels)
    selected_features = selector.get_features()

if __name__ == "__main__":
    main()

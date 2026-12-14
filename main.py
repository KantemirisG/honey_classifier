from dataset_loader.spectra_loader import SpectraLoader

def main():
    importer = SpectraLoader()
    spectra = importer.load()
    print(f"Loaded {spectra.shape[1]-1} spectra with {spectra.shape[0]} wavelengths each.")
    importer.export_spectra()
    print(f"Spectra exported to 'dataset.parquet', with size: {spectra.memory_usage(index=False).sum() / (1024**2):.2f} Mb.")

if __name__ == "__main__":
    main()

# Honey Classifier

Ταξινόμηση μελιού ως προς τη βοτανική του προέλευση από φάσματα LIBS (Laser-Induced Breakdown Spectroscopy) με machine learning.

## Δεδομένα

- 8 κλάσεις: θυμάρι (`thymari`), πεύκο (`pefko`), ανθόμελο (`anthomelo`), ερείκη (`eriki`), ηλίανθος (`ilianthos`), βαμβάκι (`vamvaki`), καστανιά (`kastania`), έλατο (`elato`).
- 50 φάσματα ανά δείγμα μελιού, 2752 μήκη κύματος (~200–1000 nm) ανά φάσμα.
- Τα raw αρχεία μπαίνουν στον φάκελο `dataset/` (δεν είναι στο git), ένας υποφάκελος ανά δείγμα.

## Δομή

- `dataset_loader/spectra_loader.py`: φορτώνει όλα τα φάσματα σε ένα DataFrame (ένα φάσμα ανά γραμμή, στήλη `target` με την κλάση) και τα εξάγει σε `dataset.parquet`.
- `dataset_loader/split.py`: train/test split ανά δείγμα, ώστε τα φάσματα ενός δείγματος να μη μοιράζονται σε train και test.
- `utils/feat_eng.py`: επιλογή περιοχών του φάσματος γύρω από συγκεκριμένες γραμμές εκπομπής (π.χ. Na, K, Ca, Mg).
- `playground/`: notebooks για πειράματα και οπτικοποίηση φασμάτων.

## Εκτέλεση

```bash
uv sync
uv run python main.py
```

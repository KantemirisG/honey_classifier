import pandas as pd
from sklearn.model_selection import train_test_split


def split_by_sample(
    spectra: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test split ανά δείγμα: τα 50 φάσματα ενός δείγματος δεν σπάνε ποτέ.

    Το split γίνεται πάνω στα δείγματα (όχι στα φάσματα), stratified ανά "target",
    και μετά κάθε φάσμα ακολουθεί το δείγμα του.

    Args:
        spectra: Ένα φάσμα ανά γραμμή, με index της μορφής "elato_0002a_01"
            και στήλη "target".
        test_size: Ποσοστό των δειγμάτων κάθε κλάσης που πάει στο test.
        random_state: Seed για το shuffle, ώστε το split να επαναλαμβάνεται.

    Returns:
        Tuple (train, test) με τις αντίστοιχες γραμμές του spectra.
    """
    samples = spectra.index.str.rsplit("_", n=1).str[0]  # "elato_0002a_01" -> "elato_0002a"
    # Ομαδοποιεί τα φάσματα ανά δείγμα και κρατά την κλάση του καθενός:
    # 13850 φάσματα -> 277 γραμμές, μία ανά δείγμα (π.χ. "elato_0002a" -> "elato").
    # Το .first() αρκεί, αφού και τα 50 φάσματα ενός δείγματος έχουν το ίδιο target.
    sample_targets = spectra["target"].groupby(samples).first()

    # Το split γίνεται στα δείγματα, όχι στα φάσματα: κάθε γραμμή είναι ένα ολόκληρο
    # δείγμα, οπότε πάει όλο είτε στο train είτε στο test. Το stratify κρατά σε κάθε
    # κλάση το ίδιο ποσοστό δειγμάτων στο test (π.χ. 20% των thymari, 20% των elato).
    _, test_targets = train_test_split(
        sample_targets,
        test_size=test_size,
        stratify=sample_targets,
        random_state=random_state,
    )

    is_test = samples.isin(test_targets.index)
    return spectra[~is_test], spectra[is_test]

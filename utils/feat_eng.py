import pandas as pd

class feature_selection:
    def __init__(self, em_sigs: list, features: pd.Series, n_pixels: int):
        self.em_sigs = em_sigs
        self.features = features
        self.n_pixels = n_pixels


        ranges = [self.create_range(em_sig, self.features, self.n_pixels) for em_sig in self.em_sigs]
        self.union_range = self.union_ranges(ranges)


    def create_range(self, nm: float, features: pd.Series, n_pixels: int) -> pd.Series:
        """
        Create a range of n_pixels around the nearest value to nm in the features series.
        """
        def find_nearest(nm: float, features: pd.Series) -> float:
            """
            Find the nearest value to nm in the features series.
            """
            return features.iloc[(features - nm).abs().argmin()] 
        
        nearest_value = find_nearest(nm, features)
        index = features.index[features == nearest_value][0]

        min_index = max(0, index - n_pixels)
        max_index = min(len(features) -1, index + n_pixels)

        return features.iloc[min_index:max_index + 1]

    def union_ranges(self, ranges: list) -> pd.Series:
        """
        Union of ranges of features.
        """
        return pd.concat(ranges).drop_duplicates().sort_values().reset_index(drop=True)
        

    def get_features(self) -> pd.Series:
        """
        Get the union of ranges of features.
        """
        return self.union_range


if __name__ == "__main__":
    import os
    path = os.path.join(".", "dataset.parquet")
    data = pd.read_parquet(path)

    features = pd.Series(data.columns.drop("target").astype(float))
    em_sigs = [400, 600, 800]  # Example emission signatures
    n_pixels = 5

    selector = feature_selection(em_sigs, features, n_pixels)
    selected_features = selector.get_features()
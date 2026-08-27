from __future__ import annotations

import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_raw_data() -> pd.DataFrame:
    """UCI ML Repository (id=383) ham verisini yükler."""
    dataset = fetch_ucirepo(id=383)
    return dataset.data.features.copy()

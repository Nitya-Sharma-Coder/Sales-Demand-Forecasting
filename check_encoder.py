
import joblib
import numpy as np
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

BASE_DIR = Path(__file__).resolve().parent

preprocessor = joblib.load(
    BASE_DIR / "model" / "preprocessor.pkl"
)

feature_names = preprocessor.feature_names_in_

for name, transformer, columns in preprocessor.transformers_:

    if name == "cat":

        encoder = transformer.named_steps["encoder"]

        for col, categories in zip(columns, encoder.categories_):

            if isinstance(col, (int, np.integer)):
                col_name = feature_names[col]
            else:
                col_name = col

            types = set(type(value).__name__ for value in categories)

            print("\nColumn:", col_name)
            print("Categories:", categories)
            print("Data types:", types)
print("Categories dtype:", categories.dtype)
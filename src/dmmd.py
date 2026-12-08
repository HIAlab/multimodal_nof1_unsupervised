"""Call Kirchler et al.'s DMMDTest on the exported encoder features."""

import os
from pathlib import Path

import numpy as np
import pandas as pd


def _load_samples(paths, treatment_column, dimension):
    features = [f"Embedding_{number}" for number in range(1, dimension + 1)]
    seen_ids = set()
    for path in paths:
        files = sorted(Path(path).glob("Embeddings_Meta*.csv"))
        if not files:
            raise FileNotFoundError(f"No Embeddings_Meta CSV files under {path}")
        for file in files:
            data = pd.read_csv(file).rename(columns={"Intervention (Boolean)": "Intervention"})
            embedding_columns = {column for column in data if column.startswith("Embedding_")}
            if embedding_columns != set(features):
                raise ValueError(f"{file}: expected exactly {dimension} embedding columns for DMMD")
            for ident, rows in data.groupby("Id", sort=True):
                if ident in seen_ids:
                    raise ValueError(f"{file}: Id {ident} appears in multiple embedding CSVs")
                seen_ids.add(ident)
                treatment = rows[treatment_column]
                if not treatment.dropna().isin((0, 1)).all():
                    raise ValueError(f"{file}: expected binary values in {treatment_column}")
                values = rows[features].to_numpy(dtype=float)
                finite = np.isfinite(values).all(axis=1)
                control = values[finite & treatment.eq(0).to_numpy()]
                intervention = values[finite & treatment.eq(1).to_numpy()]
                yield str(ident), control, intervention


def create_dmmd_test(n_perm=1000):
    """Build the upstream test for already encoded features."""
    # Older Theano, imported indirectly by deeptest, still needs this alias at import time.
    needs_bool_alias = "bool" not in vars(np)
    original_flags = os.environ.get("THEANO_FLAGS")
    flags = original_flags.split(",") if original_flags else []
    needs_blas_flag = not any(flag.partition("=")[0].strip() == "blas.ldflags" for flag in flags)
    if needs_bool_alias:
        np.bool = bool
    if needs_blas_flag:
        # Skip legacy BLAS autodetection. The upstream DMMD calculation uses NumPy directly.
        os.environ["THEANO_FLAGS"] = ",".join([*flags, "blas.ldflags="])
    try:
        from deeptest.embeddingtests import DMMDTest
    except ImportError as exc:
        raise ImportError(
            "DMMD requires Kirchler et al.'s deeptest package and its dependencies. "
            "See the optional DMMD setup in README.md."
        ) from exc
    finally:
        if needs_bool_alias:
            del np.bool
        if needs_blas_flag:
            if original_flags is None:
                os.environ.pop("THEANO_FLAGS", None)
            else:
                os.environ["THEANO_FLAGS"] = original_flags

    from torch.nn import Identity

    # The original test expects a feature extractor. The CSV already contains its output.
    return DMMDTest(model=Identity(), device="cpu", n_perm=n_perm)


def calculate_dmmd_from_embeddings(paths, treatment_column, dimension):
    """Return one upstream DMMD p-value per Id, keyed like the other tests."""
    test = create_dmmd_test()
    results = {}
    random_state = np.random.get_state()
    try:
        # The upstream test draws from NumPy's global RNG.
        np.random.seed(100)
        for ident, control, intervention in _load_samples(paths, treatment_column, dimension):
            p_value = float(test.test(control, intervention)) if len(control) and len(intervention) else np.nan
            results[ident] = {"dmmd_results": p_value}
    finally:
        np.random.set_state(random_state)
    if not results:
        raise ValueError("The embedding CSV files contain no observations with an Id.")
    return results

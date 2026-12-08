from pathlib import Path

import pandas as pd


def return_complete_data_and_pcas_from_paths_onedim(
    data_paths, treatment_column, target_column, current_rad, current_scenario
):
    frames = []
    for data_path in data_paths:
        files = sorted(Path(data_path).glob("Embeddings_Meta_*.csv"))
        if not files:
            raise FileNotFoundError(f"No Embeddings_Meta CSV files under {data_path}")

        for file in files:
            df = pd.read_csv(file).rename(columns={
                "Image Id(Id-Timestamp)": "ImageId",
                "Intervention (Boolean)": "Intervention",
                "Reconstruction Error": "RecErr",
            })
            embedding_columns = [column for column in df if column.startswith("Embedding_")]
            if embedding_columns != [target_column]:
                raise ValueError(f"{file}: expected only {target_column}, found {embedding_columns}")

            sort_columns = ["Id"]
            if "ImageId" in df:
                timepoint = df["ImageId"].astype("string").str.extract(r"^\d+_(\d+)$")[0]
                if timepoint.notna().all():
                    df["_timepoint"] = timepoint.astype(int)
                    sort_columns.append("_timepoint")
            # Otherwise keep the export order within each Id.
            df = df.sort_values(sort_columns, kind="stable").drop(columns="_timepoint", errors="ignore")
            df["Id"] = df["Id"].astype(str)
            df[treatment_column] = df[treatment_column].astype(int)
            changes = df.groupby("Id")[treatment_column].diff().fillna(0).ne(0)
            df["phase"] = changes.groupby(df["Id"]).cumsum() + 1
            phase_type = df["phase"].mod(2).map({1: "A", 0: "B"})
            df["Phase"] = phase_type + ((df["phase"] + 1) // 2).astype(str)
            df["scenario"] = current_scenario
            df["radius"] = current_rad
            frames.append(df)

    if not frames:
        raise ValueError("No embedding directories were provided.")
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        raise ValueError("The embedding CSV files contain no observations.")
    return data


def calculate_tests_from_onedim(
    prepath,
    radius,
    scenarios,
    treatment_column,
    target_column,
    tests_to_run,
    cols_to_groupby,
    alpha_level,
    sim,
    specific_dirs=(),
    *,
    return_trial_results=False,
    embeddings_dir=None,
):
    selected_tests = set(tests_to_run)
    unsupported = selected_tests - {"t-test", "lmar1", "scipy", "dmmd"}
    if unsupported or not tests_to_run:
        raise ValueError(f"Select from t-test, lmar1, scipy and dmmd. Unsupported: {sorted(unsupported)}")

    dmmd_only = selected_tests == {"dmmd"}
    if not dmmd_only:
        from src import complete_clean_test_utils as tests

    prepath = Path(prepath)
    selected = {Path(directory) for directory in specific_dirs}
    full_list = []
    for rad in radius:
        for scen in scenarios:
            if embeddings_dir is not None:
                paths = [Path(embeddings_dir)]
            elif sim:
                relative = Path(rad, scen)
                legacy = Path(f"{rad}_no_drift_white_spots_images_resized", scen)
                documented = Path(f"{rad}_simulated_images", scen)
                if selected and not any(
                    candidate in selected or candidate.parent in selected
                    for candidate in (relative, legacy, documented)
                ):
                    continue
                paths = [prepath / relative]
            else:
                paths = [prepath / directory for directory in sorted(selected or {Path(".")})]

            if not dmmd_only:
                data = return_complete_data_and_pcas_from_paths_onedim(
                    paths, treatment_column, target_column, rad, scen
                )
                ids = data["Id"].unique()
            results = []
            if "t-test" in tests_to_run:
                split_data = tests.prep_ftest_data(data, treatment_column, target_column)
                results.append(tests.ttest_all_IDs(split_data, ids, treatment_column, target_column))
            if "lmar1" in tests_to_run:
                nlme = tests.rpackages.importr("nlme")
                r_frames = {}
                for ident, group in data.groupby("Id", sort=False):
                    frame = group[[treatment_column, target_column]].rename(columns={
                        treatment_column: "Intervention",
                        target_column: "Value",
                    }).dropna()
                    with tests.localconverter(tests.ro.default_converter + tests.pandas2ri.converter):
                        r_frames[ident] = {"rfull_df": tests.ro.conversion.py2rpy(frame)}
                results.append(
                    tests.return_gls_pvalues_for_all_ids(nlme, r_frames, ids, [treatment_column])
                )
            if "scipy" in tests_to_run:
                results.append(tests.run_scipy_permutation_tests(data, ids, treatment_column, target_column))

            if "dmmd" in selected_tests:
                from src.dmmd import calculate_dmmd_from_embeddings

                dmmd_results = calculate_dmmd_from_embeddings(paths, treatment_column, dimension=1)
                results.append(dmmd_results)
                if dmmd_only:
                    ids = dmmd_results.keys()

            records = [
                (str(ident), test, value)
                for ident in ids
                for result in results
                for test, value in result[str(ident)].items()
            ]
            all_values = pd.DataFrame(records, columns=["ID", "test", "value"])
            if return_trial_results:
                full_list.append(all_values.assign(radius=rad, scenario=scen))
                continue
            if sim:
                pvalue_tests = {"ttest_results", "scipy_AB", "dmmd_results", f"lm_ar1_results_{treatment_column.lower()}"}
                pvalues = all_values.loc[all_values["test"].isin(pvalue_tests)].dropna(subset="value")
                pvalues = pvalues.assign(radius=rad, scenario=scen, significant=pvalues["value"] < alpha_level)
                full_list.append(pvalues.groupby(list(cols_to_groupby), as_index=False).agg(
                    power=("significant", "mean"), length=("significant", "size")
                ))
            else:
                full_list.append(all_values.pivot(index="ID", columns="test", values="value").reset_index())

    if not full_list:
        raise ValueError("No datasets match SPECIFIC_DIRS, RADIUS and SCENARIOS.")
    return pd.concat(full_list, ignore_index=True)

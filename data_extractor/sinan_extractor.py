from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from gluonts.dataset.arrow import ParquetWriter
from gluonts.dataset.pandas import PandasDataset
from pysus.ftp.databases.sinan import SINAN

if TYPE_CHECKING:
    from pysus.data.local import ParquetSet


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__package__)
ERRORS = []
DEFAULT_PATH = "data"

SELECTED_DISEASES = [
    "BOTU",
    "CHAG",
    "CHIK",
    "COLE",
    "COQU",
    "DERM",
    "DIFT",
    "ESQU",
    "EXAN",
    "FMAC",
    "FTIF",
    "HANS",
    "HANT",
    "HEPA",
    "INFL",
    "LEIV",
    "LEPT",
    "LERD",
    "LTAN",
    "MALA",
    "MENI",
    "NTRA",
    "PEST",
    "PFAN",
    "PNEU",
    "RAIV",
    "SDTA",
    "SIFA",
    "SIFC",
    "SIFG",
    "SRC",
    "TETA",
    "TETN",
    "TOXC",
    "TOXG",
    "TRAC",
    "TUBE",
    "VARC",
    "ZIKA",
   "DENG",
]

# Windowing configuration constants
MAX_CONSECUTIVE_ZEROS = 3
MIN_WINDOW_SIZE = 24
MAX_ZERO_RATIO = 0.3


class SinanDataExtractor:
    def __init__(
        self,
        disease_codes: list[str],
        path: str,
        frequency: str,
        max_consecutive_zeros: int = MAX_CONSECUTIVE_ZEROS,
        min_window_size: int = MIN_WINDOW_SIZE,
    ) -> None:
        self.path = path if path else DEFAULT_PATH
        self.disease_codes = disease_codes if disease_codes else SELECTED_DISEASES
        self.frequency = frequency if frequency else "ME"
        self.max_consecutive_zeros = max_consecutive_zeros
        self.min_window_size = min_window_size
        self.sinan = SINAN().load()

    def extract(self) -> None:
        logger.info(f"Extracting SINAN data to {self.path}")
        cases: list[ParquetSet] = self.sinan.download(
            self.sinan.get_files(self.disease_codes), f"{self.path}/raw"
        )
        self._preprocessing(cases)
        logger.info(f"Finished extracting SINAN data to {self.path}")
        logger.error(f"Errors: {ERRORS}")

    def _get_disease_code_by_filename(self, case: ParquetSet) -> str:
        filename = case.path.split("/")[-1]
        filename_without_extension = filename.split(".")[0]
        disease_code = "".join(filter(str.isalpha, filename_without_extension))
        assert disease_code is not None
        return disease_code

    def _get_dataset_year_by_filename(self, case: ParquetSet) -> str:
        filename = case.path.split("/")[-1]
        filename_without_extension = filename.split(".")[0]
        return "".join(filter(str.isdigit, filename_without_extension))

    def _preprocessing(self, cases: list[ParquetSet]) -> None:
        files_by_disease = defaultdict(list)

        for case in cases:
            disease_code = self._get_disease_code_by_filename(case)
            files_by_disease[disease_code].append(case)

        for disease_name in files_by_disease.keys():
            try:
                df_merged = pd.DataFrame()
                for case in files_by_disease[disease_name]:
                    dataset_year = self._get_dataset_year_by_filename(case)
                    logger.info(
                        f"Processing disease dataset: {disease_name} - {dataset_year}"
                    )
                    try:
                        df: pd.DataFrame = case.to_dataframe()

                        # Getting State code as the key
                        df["item_id"] = pd.to_numeric(
                            (df["ID_MUNICIP"].astype(str, errors="raise").str[:2]),
                            downcast="unsigned",
                        )
                        df = self.remove_inconsistent_dates(df, dataset_year)
                        df = df[["item_id", "timestamp"]]  # type: ignore
                        df_merged = pd.concat([df_merged, df], ignore_index=True)
                    except Exception as e:
                        logger.error(
                            f"Failed to load dataset: {disease_name} - {dataset_year}",
                            exc_info=True,
                        )

                # Group by unique_id and ds and sum the cases
                grouped_df = (
                    df_merged.groupby(
                        [
                            pd.Grouper(key="timestamp", freq=self.frequency),
                            "item_id",
                        ]
                    )
                    .size()
                    .reset_index(name="target")
                )

                grouped_df = self._fill_missing_date(grouped_df).sort_values(
                    by=["item_id", "timestamp"]
                )

                # Check if the two dates are too far apart
                max_date = grouped_df["timestamp"].max()
                min_date = grouped_df["timestamp"].min()
                logger.info(
                    f"Max date: {max_date}; Min date: {min_date} of {disease_name}"
                )

                if (max_date.year - min_date.year) > 25:
                    raise ValueError(
                        "There are more than 24 years between the max and min date in the dataset, it should be a problem"
                    )
                
                grouped_df = self._apply_windowing(grouped_df)
                SAVE_PATH = f"{self.path}/processed_gluonts_{str(self.frequency).lower()}"
                Path(SAVE_PATH).mkdir(parents=True, exist_ok=True)
                self.to_gluonts_format(
                    grouped_df, f"{SAVE_PATH}/{disease_name}.parquet"
                )
                logger.info(f"Saved: {disease_name} in {SAVE_PATH}")
            except Exception as e:
                logger.error(
                    f"Failed to process disease dataset: {disease_name}", exc_info=True
                )
                ERRORS.append(disease_name)
                continue
    
    def _get_default_length_threshold(self) -> int:
        """Calculate appropriate length threshold based on frequency.
        
        Returns default threshold that corresponds to approximately 6-7 years of data:
        - Monthly (M, ME, MS): 80 periods
        - Weekly (W): 350 periods
        - Daily (D): 2400 periods
        """
        freq_map = {
            "M": 80,
            "ME": 80,
            "MS": 80,
            "W": 80,
            "W-SUN": 350,
            "W-MON": 350,
            "W-TUE": 350,
            "W-WED": 350,
            "W-THU": 350,
            "W-FRI": 350,
            "W-SAT": 350,
            "D": 80,
        }
        return freq_map.get(self.frequency, 80)
    
    def _create_windowed_items(self, df: pd.DataFrame) -> list[tuple]:
        """Create non-overlapping windows for each item_id based on consecutive zero constraints.
        
        Each window must:
        - Have no more than max_consecutive_zeros consecutive zeros
        - Have no more than MAX_ZERO_RATIO of zeros at any prefix
        - Have at least min_window_size points
        
        Leading zeros are discarded. Orphaned tail windows (< min_window_size) are removed.
        
        Args:
            df: DataFrame with timestamp, item_id, and target columns.
        
        Returns:
            List of (orig_item_id, window_idx, row_indices) tuples for all valid windows.
        """
        windows = []
        
        for item_id in df["item_id"].unique():
            item_df = df[df["item_id"] == item_id].reset_index(drop=True)
            targets = item_df["target"].values
            
            # Find first non-zero index
            first_nonzero = None
            for i in range(len(targets)):
                if targets[i] != 0:
                    first_nonzero = i
                    break
            
            if first_nonzero is None:
                # All zeros, skip this item
                logger.warning(f"Item {item_id} has all zero targets, skipping")
                continue
            
            # Start from first non-zero
            current_window_start = first_nonzero
            consecutive_zeros = 0
            zero_count = 0
            window_idx = 0
            i = first_nonzero
            
            while i < len(targets):
                if targets[i] == 0:
                    consecutive_zeros += 1
                    zero_count += 1
                else:
                    consecutive_zeros = 0
                
                window_len = i - current_window_start + 1
                if window_len > 0 and (zero_count / window_len) > MAX_ZERO_RATIO:
                    # Discard current window and restart after this zero run
                    i += 1
                    while i < len(targets) and targets[i] == 0:
                        i += 1
                    current_window_start = i
                    consecutive_zeros = 0
                    zero_count = 0
                    continue
                
                # Check if we exceeded max consecutive zeros
                if consecutive_zeros > self.max_consecutive_zeros:
                    # Close current window if it's big enough
                    window_end = i - consecutive_zeros  # Exclude the zero sequence
                    window_size = window_end - current_window_start
                    if window_size >= self.min_window_size:
                        row_indices = list(range(current_window_start, window_end))
                        windows.append((item_id, window_idx, row_indices))
                        logger.debug(
                            f"Created window for item {item_id}_{window_idx}: size={window_size}"
                        )
                        window_idx += 1
                    
                    # Start new window after zero sequence
                    i += 1
                    while i < len(targets) and targets[i] == 0:
                        i += 1
                    current_window_start = i
                    consecutive_zeros = 0
                    zero_count = 0
                    continue
                
                i += 1
            
            # Handle tail window
            final_size = len(targets) - current_window_start
            if final_size >= self.min_window_size:
                row_indices = list(range(current_window_start, len(targets)))
                windows.append((item_id, window_idx, row_indices))
                logger.debug(f"Created window for item {item_id}_{window_idx}: size={final_size}")
            elif final_size > 0:
                logger.debug(f"Discarded orphaned tail window for item {item_id}: size={final_size} < {self.min_window_size}")
        
        return windows
    
    def _apply_windowing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply windowing to create suffixed item_ids for each window.
        
        Args:
            df: DataFrame with timestamp, item_id, and target columns.
        
        Returns:
            DataFrame with new windowed item_ids (format: "{orig_id}_{window_idx}").
        """
        windows = self._create_windowed_items(df)
        
        if not windows:
            raise ValueError("No valid windows created after applying windowing constraints.")
        
        windowed_rows = []
        for orig_item_id, window_idx, row_indices in windows:
            item_df = df[df["item_id"] == orig_item_id].reset_index(drop=True)
            window_data = item_df.iloc[row_indices].copy()
            window_data["item_id"] = f"{orig_item_id}_{window_idx}"
            windowed_rows.append(window_data)
        
        windowed_df = pd.concat(windowed_rows, ignore_index=True).sort_values(
            by=["item_id", "timestamp"]
        )
        
        logger.info(
            f"Created {len(windows)} windows from {len(df['item_id'].unique())} original items. "
            f"New dataset has {len(windowed_df['item_id'].unique())} windowed items."
        )
        
        return windowed_df
    def _fill_missing_date(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fills missing dates with 0 cases in the provided DataFrame based on the selected frequency.

        This method ensures that all dates within the range of the dataset are represented according to the specified frequency,
        even if there are no notifications for some periods. This is important because the absence of notifications in a period
        means that period does not appear in the dataset and there are no notifications in SINAN. While this approach does not
        address the issue of underreporting, it ensures consistency in the time series data by not artificially inflating or
        deflating the number of cases. The subnotification can be a problem, but it may occur even in periods with notifications,
        so, in the same way we do not increase the number of cases, we do not decrease it.
        """
        all_dates = pd.date_range(
            start=df["timestamp"].min(),
            end=df["timestamp"].max(),
            freq=self.frequency,
        )
        all_items = df["item_id"].unique()

        idx = pd.MultiIndex.from_product(
            [all_dates, all_items],
            names=["timestamp", "item_id"],
        )

        return (
            df.set_index(["timestamp", "item_id"])
            .reindex(idx, fill_value=0)
            .reset_index()
        )

    def remove_inconsistent_dates(
        self, df: pd.DataFrame, dataset_year: str
    ) -> pd.DataFrame:
        df["timestamp"] = pd.to_datetime(df["DT_NOTIFIC"], errors="coerce")
        failed_notif = df["DT_NOTIFIC"].isna() & ~df["DT_NOTIFIC"].isna()
        if failed_notif.any():
            logger.warning(
                f"Failed to convert {failed_notif.sum()} notification dates:"
            )
            logger.warning(df["DT_NOTIFIC"][failed_notif].value_counts())
        year_threshold = 1998
        early_dates = df[df["timestamp"].dt.year < year_threshold]
        if not early_dates.empty:
            logger.warning(
                f"Found {len(early_dates)} rows with dates before {year_threshold}:"
            )
            logger.warning(early_dates[["DT_NOTIFIC"]])
            df = df[df["timestamp"].dt.year >= year_threshold]  # type: ignore
        # Log and drop invalid rows in one operation
        if df["timestamp"].isna().any():
            logger.warning(f"Dropping rows with invalid dates")
            df = df.dropna(subset=["timestamp"])
        return df

    def to_gluonts_format(self, df: pd.DataFrame, path: str) -> None:
        df.set_index(["timestamp"], inplace=True)
        gluonts_df = PandasDataset.from_long_dataframe(df, item_id="item_id", freq=self.frequency)
        ParquetWriter(metadata={"freq": self.frequency}).write_to_file(gluonts_df, path)


if __name__ == "__main__":
    extractor = SinanDataExtractor(
        disease_codes=SELECTED_DISEASES,
        path=DEFAULT_PATH,
        frequency="ME",
        split_rate=None,
    )
    extractor.extract()

# new_fred_tools.py
"""
FRED Economic Data Analysis Tools

A comprehensive toolkit for downloading, transforming, and analyzing economic data
from the Federal Reserve Economic Data (FRED) database.

Requirements:
    pip install pandas fredapi matplotlib numpy scipy pyarrow

Usage:
    from new_fred_tools import FREDDataManager
    
    fred = FREDDataManager(api_key='your_api_key')
    fred.fetch_series(['GDP', 'UNRATE'], start_date='2010-01-01')
    fred.add_series('GDP', 100)
    fred.pct_change('UNRATE')
    fred.visualize()
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Union, List, Optional, Tuple, Literal
from datetime import datetime
from fredapi import Fred
from scipy import stats
from dotenv import load_dotenv
import os
import json

load_dotenv()

class FREDDataManager:
    """
    Main class for managing FRED economic data operations.
    
    Attributes:
        api_key (str): FRED API key for data access
        data (pd.DataFrame): Main dataframe containing all series
        metadata (dict): Tracking information for transformations
        fred (Fred): FRED API client instance
        data_file (str): Path to persistent data file
        meta_file (str): Path to persistent metadata file
    """
    
    def __init__(self, api_key: str):
        """
        Initialize the FRED Data Manager.
        
        Args:
            api_key: Your FRED API key (get from https://fred.stlouisfed.org/docs/api/api_key.html)
        """
        self.api_key = api_key
        self.fred = Fred(api_key=api_key)
        self.data_file = 'fred_data.parquet'
        self.meta_file = 'fred_metadata.json'
        self.load_state()
    
    def load_state(self):
        """Load persistent state from files if they exist."""
        if os.path.exists(self.data_file):
            self.data = pd.read_parquet(self.data_file)
            print(f"Loaded data from {self.data_file} (shape: {self.data.shape})")
        else:
            self.data = pd.DataFrame()
        
        if os.path.exists(self.meta_file):
            with open(self.meta_file, 'r') as f:
                self.metadata = json.load(f)
            print(f"Loaded metadata from {self.meta_file}")
        else:
            self.metadata = {
                'series_info': {},
                'transformations': [],
                'frequency': None
            }
    
    def save_state(self):
        """Save current state to persistent files."""
        if not self.data.empty:
            self.data.to_parquet(self.data_file)
        with open(self.meta_file, 'w') as f:
            json.dump(self.metadata, f, default=str, indent=2)
        print(f"Saved state to {self.data_file} and {self.meta_file}")
    
    def delete_series(self, series_name: str):
        """Delete a series from the database."""
        if series_name in self.data.columns:
            self.data.drop(columns=[series_name], inplace=True)
            if series_name in self.metadata['series_info']:
                del self.metadata['series_info'][series_name]
            # Clean transformations that use or output this series
            self.metadata['transformations'] = [
                t for t in self.metadata['transformations'] 
                if t.get('output') != series_name and series_name not in t.get('inputs', [])
            ]
            self.save_state()
        else:
            raise ValueError(f"Series {series_name} not found.")
    
    def fetch_series(
        self,
        series_ids: Union[str, List[str]],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        normalize_frequency: Union[str, dict] = 'auto',
        method: Literal['downsample', 'upsample'] = 'downsample'
    ) -> pd.DataFrame:
        """
        Download FRED series and normalize frequencies.
        
        Args:
            series_ids: Single series ID or list of series IDs (e.g., 'GDP', ['GDP', 'UNRATE'])
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            normalize_frequency: Target frequency for normalization
                - String: 'auto', 'daily', 'monthly', 'quarterly', 'annual' (applies to all series)
                - Dict: Per-series frequency specification, e.g., {'GDP': 'quarterly', 'UNRATE': 'monthly'}
                - 'auto': Use least frequent series
                - 'native': Keep each series at its original frequency (no normalization)
            method: Normalization method
                - 'downsample': Aggregate higher frequency to lower (default)
                - 'upsample': Fill lower frequency to higher (forward fill)
        
        Returns:
            pd.DataFrame: Normalized dataframe with all series
        
        Example:
            >>> fred = FREDDataManager(api_key='abc123')
            >>> # All series at monthly frequency
            >>> fred.fetch_series(['GDP', 'UNRATE'], start_date='2020-01-01', normalize_frequency='monthly')
            >>> # Per-series frequency control
            >>> fred.fetch_series(['GDP', 'GNPC96', 'UNRATE'], 
            ...                   normalize_frequency={'GDP': 'quarterly', 'GNPC96': 'quarterly', 'UNRATE': 'monthly'})
            >>> # Keep native frequencies
            >>> fred.fetch_series(['GDP', 'UNRATE'], normalize_frequency='native')
        """
        if isinstance(series_ids, str):
            series_ids = [series_ids]
        
        # Download all series
        series_data = {}
        series_frequencies = {}
        
        for series_id in series_ids:
            # Check if series already exists and if we need to extend the date range
            need_fetch = True
            fetch_start = start_date
            fetch_end = end_date
            
            if series_id in self.metadata['series_info'] and series_id in self.data.columns:
                # Check if target frequency matches existing frequency
                existing_target_freq = self.metadata['series_info'][series_id].get('target_frequency')
                requested_target_freq = None
                if isinstance(normalize_frequency, dict):
                    requested_target_freq = normalize_frequency.get(series_id)
                    if requested_target_freq:
                        freq_map = {'daily': 'D', 'monthly': 'M', 'quarterly': 'Q', 'annual': 'A', 'native': None}
                        requested_target_freq = freq_map.get(requested_target_freq, requested_target_freq)
                elif normalize_frequency and normalize_frequency != 'auto' and normalize_frequency != 'native':
                    freq_map = {'daily': 'D', 'monthly': 'M', 'quarterly': 'Q', 'annual': 'A'}
                    requested_target_freq = freq_map.get(normalize_frequency, normalize_frequency)
                
                # If target frequency differs, we need to refetch and renormalize
                if requested_target_freq and existing_target_freq and requested_target_freq != existing_target_freq:
                    print(f"Series {series_id} exists but at different frequency ({existing_target_freq} vs requested {requested_target_freq}), will refetch and renormalize.")
                    need_fetch = True
                else:
                    # Series exists - check if we need to extend the date range
                    existing_series = self.data[series_id].dropna()
                    if len(existing_series) > 0:
                        existing_start = pd.to_datetime(existing_series.index.min())
                        existing_end = pd.to_datetime(existing_series.index.max())
                        
                        # Convert requested dates to datetime for comparison
                        req_start = pd.to_datetime(start_date) if start_date else None
                        req_end = pd.to_datetime(end_date) if end_date else None
                        
                        # If start_date is None ("first"), we always need to check if we have earliest data
                        # If end_date is None ("latest"), we always need to check if we have latest data
                        needs_earlier = (req_start is None) or (req_start and existing_start and req_start < existing_start)
                        needs_later = (req_end is None) or (req_end and existing_end and req_end > existing_end)
                        
                        # Check if requested range is fully covered
                        if not needs_earlier and not needs_later:
                            # Check if we have data covering the full requested range
                            if (req_start is None or req_start >= existing_start) and (req_end is None or req_end <= existing_end):
                                print(f"Series {series_id} already in persistent data with sufficient date range and correct frequency, skipping fetch.")
                                need_fetch = False
                            else:
                                # Need to fetch the full requested range
                                need_fetch = True
                        else:
                            # Need to extend the date range
                            if needs_earlier:
                                print(f"Series {series_id} exists but needs earlier data (requested: {'earliest' if req_start is None else req_start.date()}, have: {existing_start.date()})")
                            if needs_later:
                                print(f"Series {series_id} exists but needs later data (requested: {'latest' if req_end is None else req_end.date()}, have: {existing_end.date()})")
                            # Fetch the full requested range (will merge with existing data)
                            need_fetch = True
            
            if not need_fetch:
                continue
                
            try:
                series = self.fred.get_series(
                    series_id,
                    observation_start=fetch_start,
                    observation_end=fetch_end
                )
                series_data[series_id] = series
                
                # Get series info (only if not already in metadata)
                if series_id not in self.metadata['series_info']:
                    info = self.fred.get_series_info(series_id)
                    series_frequencies[series_id] = info.frequency_short
                    self.metadata['series_info'][series_id] = {
                        'title': info.title,
                        'frequency': info.frequency_short,
                        'units': info.units,
                        'seasonal_adjustment': info.seasonal_adjustment_short
                    }
                else:
                    # Use existing frequency info
                    series_frequencies[series_id] = self.metadata['series_info'][series_id].get('frequency', 'Q')
                
            except Exception as e:
                print(f"Error fetching {series_id}: {e}")
                continue
        
        if not series_data:
            # No new data was fetched (all series already had sufficient data)
            # Still check if we need to recalculate derived series based on the requested series
            # (in case they were requested but already existed)
            return self.data
        
        # Frequency mapping
        freq_map = {
            'daily': 'D', 'monthly': 'M', 
            'quarterly': 'Q', 'annual': 'A',
            'native': None  # Special value to keep original frequency
        }
        
        # Determine target frequency for each series
        if isinstance(normalize_frequency, dict):
            # Per-series frequency specification
            series_target_freqs = {}
            for series_id in series_data.keys():
                if series_id in normalize_frequency:
                    freq_spec = normalize_frequency[series_id]
                    if freq_spec == 'native':
                        series_target_freqs[series_id] = series_frequencies[series_id]
                    else:
                        series_target_freqs[series_id] = freq_map.get(freq_spec, 'M')
                else:
                    # If not specified, use native frequency
                    series_target_freqs[series_id] = series_frequencies[series_id]
        else:
            # String specification - applies to all series
            if normalize_frequency == 'auto':
                freq_order = {'D': 0, 'W': 1, 'M': 2, 'Q': 3, 'A': 4}
                target_freq = max(series_frequencies.values(), key=lambda x: freq_order.get(x, 0))
                series_target_freqs = {series_id: target_freq for series_id in series_data.keys()}
            elif normalize_frequency == 'native':
                # Keep each series at its native frequency
                series_target_freqs = {series_id: series_frequencies[series_id] for series_id in series_data.keys()}
            else:
                target_freq = freq_map.get(normalize_frequency, 'M')
                series_target_freqs = {series_id: target_freq for series_id in series_data.keys()}
        
        # Normalize each series to its target frequency
        normalized_data = {}
        for series_id, series in series_data.items():
            target_freq = series_target_freqs[series_id]
            native_freq = series_frequencies[series_id]
            print(f"[DEBUG] Normalizing {series_id}: native={native_freq}, target={target_freq}, series_length={len(series)}")
            
            # Ensure series has DatetimeIndex
            if not isinstance(series.index, pd.DatetimeIndex):
                series.index = pd.to_datetime(series.index)
            
            normalized_series = self._normalize_frequency(
                series, target_freq, method
            )
            print(f"[DEBUG] After normalization: {series_id} length={len(normalized_series)}, index_range={normalized_series.index.min()} to {normalized_series.index.max()}")
            normalized_data[series_id] = normalized_series
        
        # Combine new data
        new_df = pd.DataFrame(normalized_data)
        
        # Append to existing data if present
        if self.data.empty:
            self.data = new_df
        else:
            # Check each series being added/updated
            for col in new_df.columns:
                target_freq = series_target_freqs.get(col)
                existing_target_freq = None
                if col in self.metadata.get('series_info', {}):
                    existing_target_freq = self.metadata['series_info'][col].get('target_frequency')
                
                # If target frequency is specified and differs from existing, replace entirely
                # This prevents monthly data from being reindexed to daily
                if target_freq and existing_target_freq and target_freq != existing_target_freq:
                    print(f"Replacing {col} entirely (frequency change: {existing_target_freq} -> {target_freq})")
                    # Remove the old column to avoid frequency conflicts
                    if col in self.data.columns:
                        self.data = self.data.drop(columns=[col])
                
                # Now add/update the column
                if col not in self.data.columns:
                    # New column - add it
                    # Use union index but the new column will have its correct frequency
                    union_index = self.data.index.union(new_df.index)
                    self.data = self.data.reindex(union_index)
                    self.data[col] = new_df[col].reindex(union_index)
                else:
                    # Existing column - merge values
                    existing_col = self.data[col].dropna()
                    new_col = new_df[col].dropna()
                    
                    # Merge: combine both, preferring new values where they overlap
                    # Use the union of non-null indices from both
                    combined_index = existing_col.index.union(new_col.index)
                    
                    # Create merged series: new values take precedence
                    merged_series = pd.Series(index=combined_index, dtype=float)
                    # First add existing values
                    merged_series.loc[existing_col.index] = existing_col.values
                    # Then overwrite with new values (new takes precedence)
                    merged_series.loc[new_col.index] = new_col.values
                    
                    # Update the dataframe
                    union_index = self.data.index.union(combined_index)
                    self.data = self.data.reindex(union_index)
                    self.data[col] = merged_series.reindex(union_index)
        
        # Update global frequency if not set (use most common target frequency)
        if self.metadata['frequency'] is None:
            from collections import Counter
            freq_counts = Counter(series_target_freqs.values())
            self.metadata['frequency'] = freq_counts.most_common(1)[0][0]
        
        # Store per-series target frequencies in metadata
        for series_id, target_freq in series_target_freqs.items():
            if series_id in self.metadata['series_info']:
                self.metadata['series_info'][series_id]['target_frequency'] = target_freq
        
        # Recalculate derived series that depend on the newly fetched/updated series
        self._recalculate_derived_series(list(series_data.keys()))
        
        self.save_state()
        
        # Print summary
        print(f"Fetched {len(series_data)} new series:")
        for series_id in series_data.keys():
            native_freq = series_frequencies[series_id]
            target_freq = series_target_freqs[series_id]
            if native_freq == target_freq:
                print(f"  - {series_id}: {native_freq} (native frequency)")
            else:
                print(f"  - {series_id}: {native_freq} -> {target_freq}")
        print(f"Date range: {self.data.index.min()} to {self.data.index.max()}")
        print(f"Shape: {self.data.shape}")
        
        return self.data
    
    def _normalize_frequency(
        self,
        series: pd.Series,
        target_freq: str,
        method: str
    ) -> pd.Series:
        """
        Internal method to normalize a series to target frequency.
        
        Args:
            series: Input series
            target_freq: Target frequency code (D, M, Q, A, etc.)
            method: 'downsample' or 'upsample'
        
        Returns:
            pd.Series: Normalized series
        """
        # Ensure series has DatetimeIndex
        if not isinstance(series.index, pd.DatetimeIndex):
            series.index = pd.to_datetime(series.index)
        
        # If target_freq is None (native), return as-is
        if target_freq is None:
            return series
        
        # Drop NaN values before resampling to avoid issues
        series_clean = series.dropna()
        if len(series_clean) == 0:
            return series
        
        if method == 'downsample':
            # Aggregate to lower frequency (use last value by default)
            # For monthly, this takes the last value of each month
            resampled = series_clean.resample(target_freq).last()
            print(f"[DEBUG] Resampled from {len(series_clean)} to {len(resampled)} points using frequency {target_freq}")
            return resampled
        else:  # upsample
            # Fill to higher frequency (forward fill)
            resampled = series_clean.resample(target_freq).ffill()
            print(f"[DEBUG] Upsampled from {len(series_clean)} to {len(resampled)} points using frequency {target_freq}")
            return resampled
    
    def apply_operation(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        operation: Literal['+', '-', '*', '/', '^'],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Apply binary operation between two series or a series and constant.
        
        Args:
            series1: First series name or constant value
            series2: Second series name or constant value
            operation: Operation to perform: '+', '-', '*', '/'
            new_name: Name for the resulting series (auto-generated if None)
        
        Returns:
            pd.Series: Result of the operation
        
        Example:
            >>> # Add GDP and consumption
            >>> fred.apply_operation('GDP', 'CONSUMPTION', '+', 'TOTAL_DEMAND')
            
            >>> # Subtract 100 from interest rate
            >>> fred.apply_operation('FEDFUNDS', 100, '-', 'ADJUSTED_RATE')
            
            >>> # Raise series to power
            >>> fred.apply_operation('GDP', 2, '^', 'GDP_SQUARED')
        """
        # Get series or use constant
        if isinstance(series1, str):
            if series1 not in self.data.columns:
                raise KeyError(f"Series '{series1}' not found in data. Available columns: {list(self.data.columns)}")
            val1 = self.data[series1]
        else:
            val1 = series1
            
        if isinstance(series2, str):
            if series2 not in self.data.columns:
                raise KeyError(f"Series '{series2}' not found in data. Available columns: {list(self.data.columns)}")
            val2 = self.data[series2]
        else:
            val2 = series2
        
        # Perform operation
        ops = {'+': lambda x, y: x + y,
               '-': lambda x, y: x - y,
               '*': lambda x, y: x * y,
               '/': lambda x, y: x / y,
               '^': lambda x, y: x ** y}
        
        result = ops[operation](val1, val2)
        
        # Generate name if not provided
        if new_name is None:
            s1_name = series1 if isinstance(series1, str) else str(series1)
            s2_name = series2 if isinstance(series2, str) else str(series2)
            new_name = f"{s1_name}{operation}{s2_name}"
        
        # Create a new Series with the correct name to ensure proper naming
        result_series = pd.Series(result.values, index=result.index, name=new_name)
        
        # If the series already exists, we're recalculating it (e.g., after fetching more source data)
        if new_name in self.data.columns:
            print(f"Recalculating existing series '{new_name}' with updated source data")
        
        # Add to dataframe with the new_name as the column name
        self.data[new_name] = result_series
        
        # Track transformation (only add if not already tracking this exact transformation)
        transformation = {
            'type': 'operation',
            'operation': operation,
            'inputs': [series1, series2],
            'output': new_name
        }
        # Remove old transformation if it exists and add new one
        self.metadata['transformations'] = [
            t for t in self.metadata['transformations'] 
            if not (t.get('type') == 'operation' and t.get('output') == new_name)
        ]
        self.metadata['transformations'].append(transformation)
        
        self.save_state()
        
        return result_series
    
    def add_series(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """Convenience method for addition."""
        return self.apply_operation(series1, series2, '+', new_name)
    
    def subtract_series(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """Convenience method for subtraction."""
        return self.apply_operation(series1, series2, '-', new_name)
    
    def multiply_series(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """Convenience method for multiplication."""
        return self.apply_operation(series1, series2, '*', new_name)
    
    def divide_series(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """Convenience method for division."""
        return self.apply_operation(series1, series2, '/', new_name)
    
    def power_series(
        self,
        series1: Union[str, float],
        series2: Union[str, float],
        new_name: Optional[str] = None
    ) -> pd.Series:
        """Convenience method for exponentiation (series1^series2)."""
        return self.apply_operation(series1, series2, '^', new_name)
    
    def pct_change(
        self,
        series_name: str,
        periods: int = 1,
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Calculate percentage change for a series.
        
        Args:
            series_name: Name of the series to transform
            periods: Periods to shift for calculating change (default: 1)
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Percentage change series
        
        Example:
            >>> # Month-over-month change
            >>> fred.pct_change('GDP', periods=1)
            
            >>> # Year-over-year change
            >>> fred.pct_change('CPI', periods=12, new_name='CPI_YOY')
        """
        result = self.data[series_name].pct_change(periods, fill_method=None) * 100
        
        if new_name is None:
            new_name = f"{series_name}_pct_change_{periods}"
        
        # Create a new Series with the correct name to ensure proper naming
        result_series = pd.Series(result.values, index=result.index, name=new_name)
        
        # Add to dataframe with the new_name as the column name
        self.data[new_name] = result_series
        
        self.metadata['transformations'].append({
            'type': 'pct_change',
            'input': series_name,
            'periods': periods,
            'output': new_name
        })
        
        self.save_state()
        
        return result_series
    
    def annualize_return(
        self,
        series_name: str,
        periods_per_year: float,
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Annualize returns for a series.
        
        Formula: ((value(t) / value(t-1)) ^ periods_per_year) - 1) * 100
        
        Args:
            series_name: Name of the series to annualize
            periods_per_year: Number of periods per year (12 for monthly, 4 for quarterly). Can be fractional for multi-year annualization.
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Annualized return series
        
        Example:
            >>> # Annualize monthly CPI
            >>> fred.annualize_return('CPI', periods_per_year=12)
        """
        series = self.data[series_name]
        result = ((series / series.shift(1)) ** periods_per_year - 1) * 100
        
        if new_name is None:
            new_name = f"{series_name}_annualized"
        
        self.data[new_name] = result
        
        self.metadata['transformations'].append({
            'type': 'annualize',
            'input': series_name,
            'periods_per_year': periods_per_year,
            'output': new_name
        })
        
        self.save_state()
        
        return result
    
    def log_transform(
        self,
        series_name: str,
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Calculate natural logarithm of a series.
        
        Args:
            series_name: Name of the series to transform
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Log-transformed series
        
        Example:
            >>> fred.log_transform('GDP')
        """
        result = np.log(self.data[series_name])
        
        if new_name is None:
            new_name = f"log_{series_name}"
        
        # Create a new Series with the correct name to ensure proper naming
        result_series = pd.Series(result.values, index=result.index, name=new_name)
        
        self.data[new_name] = result_series
        
        self.metadata['transformations'].append({
            'type': 'log',
            'input': series_name,
            'output': new_name
        })
        
        self.save_state()
        
        return result_series
    
    def lag_series(
        self,
        series_name: str,
        periods: int,
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Create lagged version of a series.
        
        Args:
            series_name: Name of the series to lag
            periods: Number of periods to lag (positive) or lead (negative)
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Lagged series
        
        Example:
            >>> # Lag GDP by 1 period
            >>> fred.lag_series('GDP', periods=1)
            
            >>> # Lead unemployment by 2 periods
            >>> fred.lag_series('UNRATE', periods=-2)
        """
        result = self.data[series_name].shift(periods)
        
        if new_name is None:
            direction = 'lag' if periods > 0 else 'lead'
            new_name = f"{series_name}_{direction}_{abs(periods)}"
        
        self.data[new_name] = result
        
        self.metadata['transformations'].append({
            'type': 'lag',
            'input': series_name,
            'periods': periods,
            'output': new_name
        })
        
        self.save_state()
        
        return result
    
    def moving_average(
        self,
        series_name: str,
        window: int,
        ma_type: Literal['simple', 'exponential'] = 'simple',
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Calculate moving average of a series.
        
        Args:
            series_name: Name of the series
            window: Size of the moving window
            ma_type: Type of moving average ('simple' or 'exponential')
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Moving average series
        
        Example:
            >>> # 12-month simple moving average
            >>> fred.moving_average('UNRATE', window=12, ma_type='simple')
            
            >>> # 3-month exponential moving average
            >>> fred.moving_average('GDP', window=3, ma_type='exponential')
        """
        if ma_type == 'simple':
            result = self.data[series_name].rolling(window=window).mean()
        else:  # exponential
            result = self.data[series_name].ewm(span=window, adjust=False).mean()
        
        if new_name is None:
            ma_abbrev = 'SMA' if ma_type == 'simple' else 'EMA'
            new_name = f"{series_name}_{ma_abbrev}_{window}"
        
        self.data[new_name] = result
        
        self.metadata['transformations'].append({
            'type': 'moving_average',
            'ma_type': ma_type,
            'input': series_name,
            'window': window,
            'output': new_name
        })
        
        self.save_state()
        
        return result
    
    def year_over_year(
        self,
        series_name: str,
        new_name: Optional[str] = None
    ) -> pd.Series:
        """
        Calculate year-over-year percentage change.
        
        Automatically determines periods based on data frequency.
        
        Args:
            series_name: Name of the series
            new_name: Name for the resulting series
        
        Returns:
            pd.Series: Year-over-year change series
        
        Example:
            >>> fred.year_over_year('CPI')
        """
        freq_periods = {'D': 365, 'W': 52, 'M': 12, 'Q': 4, 'A': 1}
        periods = freq_periods.get(self.metadata['frequency'], 12)
        
        return self.pct_change(series_name, periods=periods, new_name=new_name)
    
    def linear_regression(
        self,
        y_series: str,
        x_series: Union[str, List[str]],
        include_constant: bool = True
    ) -> dict:
        """
        Perform linear regression analysis.
        
        Args:
            y_series: Dependent variable (series name)
            x_series: Independent variable(s) (series name or list of names)
            include_constant: Whether to include intercept term
        
        Returns:
            dict: Regression results including coefficients, R², p-values
        
        Example:
            >>> # Simple regression
            >>> results = fred.linear_regression('UNRATE', 'GDP')
            
            >>> # Multiple regression
            >>> results = fred.linear_regression('UNRATE', ['GDP', 'INFLATION'])
        """
        if isinstance(x_series, str):
            x_series = [x_series]
        
        # Prepare data (drop NaN)
        regression_data = self.data[[y_series] + x_series].dropna()
        y = regression_data[y_series]
        X = regression_data[x_series]
        
        if include_constant:
            X = pd.DataFrame({
                'const': 1,
                **{col: X[col] for col in X.columns}
            })
        
        # Perform regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            X.iloc[:, 1] if len(x_series) == 1 else X.mean(axis=1), y
        )
        
        results = {
            'coefficients': {'intercept': intercept} if include_constant else {},
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'std_error': std_err,
            'n_observations': len(regression_data)
        }
        
        # Add slope for each x variable
        for i, var in enumerate(x_series):
            results['coefficients'][var] = slope if len(x_series) == 1 else X.iloc[:, i+1].corr(y)
        
        return results
    
    def correlation_matrix(
        self,
        series_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix for specified series.
        
        Args:
            series_names: List of series names (uses all if None)
        
        Returns:
            pd.DataFrame: Correlation matrix
        
        Example:
            >>> corr = fred.correlation_matrix(['GDP', 'UNRATE', 'INFLATION'])
        """
        if series_names is None:
            series_names = self.data.columns.tolist()
        
        return self.data[series_names].corr()
    
    def summary_statistics(
        self,
        series_names: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Calculate summary statistics for series.
        
        Args:
            series_names: List of series names (uses all if None)
            start_date: Start date for calculation period
            end_date: End date for calculation period
        
        Returns:
            pd.DataFrame: Summary statistics (mean, std, min, max, etc.)
        
        Example:
            >>> stats = fred.summary_statistics(['GDP', 'UNRATE'])
        """
        if series_names is None:
            series_names = self.data.columns.tolist()
        
        data = self.data[series_names]
        
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]
        
        return data.describe()
    
    def visualize(
        self,
        series_names: Optional[List[str]] = None,
        chart_type: Literal['line', 'bar', 'scatter'] = 'line',
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
        show_observations: bool = True,
        dual_axis: bool = False
    ) -> plt.Figure:
        """
        Create visualization of series data.
        
        Args:
            series_names: List of series to plot (plots all if None)
            chart_type: Type of chart ('line', 'bar', 'scatter')
            title: Chart title (auto-generated if None)
            ylabel: Y-axis label
            figsize: Figure size (width, height)
            show_observations: Whether to print interesting observations
            dual_axis: Use dual y-axes for 2 series with different scales (default False)
        
        Returns:
            matplotlib.figure.Figure: The figure object
        
        Example:
            >>> fred.visualize(['GDP', 'UNRATE'], chart_type='line')
            >>> fred.visualize(['GDP', 'GFDEBTN'], dual_axis=True)  # For different scales
        """
        if series_names is None:
            series_names = self.data.columns.tolist()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        plot_data = self.data[series_names]
        
        # Check if dual axis should be used automatically
        if len(series_names) == 2 and not dual_axis:
            # Auto-detect if scales are very different (ratio > 100)
            s1_range = plot_data[series_names[0]].max() - plot_data[series_names[0]].min()
            s2_range = plot_data[series_names[1]].max() - plot_data[series_names[1]].min()
            if s1_range > 0 and s2_range > 0:
                ratio = max(s1_range / s2_range, s2_range / s1_range)
                if ratio > 100:
                    dual_axis = True
                    print(f"Auto-detected large scale difference (ratio: {ratio:.1f}), using dual y-axes")
        
        if dual_axis and len(series_names) == 2 and chart_type == 'line':
            # Plot first series on left y-axis
            color1 = 'tab:blue'
            ax.set_xlabel('Date')
            ax.set_ylabel(series_names[0], color=color1)
            
            # Drop NaN values for each series independently
            series1 = plot_data[series_names[0]].dropna()
            line1 = ax.plot(series1.index, series1.values, 
                          color=color1, linewidth=2, label=series_names[0])
            ax.tick_params(axis='y', labelcolor=color1)
            
            # Create second y-axis for second series
            ax2 = ax.twinx()
            color2 = 'tab:orange'
            ax2.set_ylabel(series_names[1], color=color2)
            
            series2 = plot_data[series_names[1]].dropna()
            line2 = ax2.plot(series2.index, series2.values, 
                           color=color2, linewidth=2, label=series_names[1])
            ax2.tick_params(axis='y', labelcolor=color2)
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc='upper left')
            
        elif chart_type == 'line':
            # Plot each series individually, dropping NaN values per series
            # This handles sparse data (e.g., quarterly data in daily-indexed dataframe)
            for series_name in series_names:
                series = plot_data[series_name].dropna()
                if len(series) > 0:
                    ax.plot(series.index, series.values, linewidth=2, label=series_name)
            ax.legend(loc='best')
        elif chart_type == 'bar':
            plot_data.plot.bar(ax=ax)
            ax.legend(loc='best')
        elif chart_type == 'scatter' and len(series_names) == 2:
            ax.scatter(plot_data.iloc[:, 0], plot_data.iloc[:, 1], alpha=0.6)
            ax.set_xlabel(series_names[0])
            ax.set_ylabel(series_names[1])
        
        if title is None:
            title = f"FRED Data: {', '.join(series_names)}"
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        if ylabel and not dual_axis:
            ax.set_ylabel(ylabel)
        
        if not dual_axis or chart_type != 'line' or len(series_names) != 2:
            ax.set_xlabel('Date')
        
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Generate observations
        if show_observations:
            self._print_observations(series_names)
        
        return fig
    
    def _recalculate_derived_series(self, updated_series: List[str]):
        """
        Recalculate derived series that depend on the updated source series.
        Handles nested dependencies (e.g., if FGRECPT is updated, recalculate FGRECPT/GDP, then FGRECPT/GDP*100.0).
        
        Args:
            updated_series: List of series IDs that were just fetched/updated
        """
        if not self.metadata.get('transformations'):
            return
        
        # Track which series we've recalculated to avoid infinite loops
        recalculated = set()
        # Keep processing until no more series need recalculation
        changed = True
        
        while changed:
            changed = False
            # Find transformations that depend on the updated series
            for transformation in self.metadata['transformations']:
                if transformation.get('type') != 'operation':
                    continue
                
                inputs = transformation.get('inputs', [])
                output = transformation.get('output')
                operation = transformation.get('operation')
                
                if not output or output in recalculated:
                    continue
                
                # Check if any input is in the updated series (or was just recalculated)
                depends_on_updated = False
                for inp in inputs:
                    if isinstance(inp, str) and (inp in updated_series or inp in recalculated):
                        depends_on_updated = True
                        break
                
                if depends_on_updated:
                    # Recalculate this derived series
                    try:
                        series1 = inputs[0]
                        series2 = inputs[1]
                        # Use apply_operation which will recalculate using current data
                        self.apply_operation(series1, series2, operation, output)
                        recalculated.add(output)
                        updated_series.append(output)  # Add to updated list for next iteration
                        changed = True
                        print(f"Auto-recalculated derived series '{output}' after updating source data")
                    except Exception as e:
                        print(f"Warning: Could not auto-recalculate '{output}': {e}")
    
    def _print_observations(self, series_names: List[str]):
        """Print interesting observations about the data."""
        print("\n" + "="*60)
        print("KEY OBSERVATIONS")
        print("="*60)
        
        for series in series_names:
            data = self.data[series].dropna()
            
            if len(data) == 0:
                continue
            
            print(f"\n{series}:")
            print(f"  • Current value: {data.iloc[-1]:.2f}")
            print(f"  • Mean: {data.mean():.2f}, Std Dev: {data.std():.2f}")
            print(f"  • Min: {data.min():.2f} ({data.idxmin().strftime('%Y-%m-%d')})")
            print(f"  • Max: {data.max():.2f} ({data.idxmax().strftime('%Y-%m-%d')})")
            
            # Recent trend
            if len(data) >= 3:
                recent_change = ((data.iloc[-1] / data.iloc[-3]) - 1) * 100
                trend = "increasing" if recent_change > 0 else "decreasing"
                print(f"  • Recent trend: {trend} ({recent_change:+.1f}% over last 3 periods)")
        
        print("\n" + "="*60)
    
    def to_csv(self, filename: str):
        """Export data to CSV file."""
        self.data.to_csv(filename)
        print(f"Data exported to {filename}")
    
    def to_excel(self, filename: str):
        """Export data to Excel file."""
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            self.data.to_excel(writer, sheet_name='Data')
            
            # Add metadata sheet
            metadata_df = pd.DataFrame([
                {'key': k, 'value': str(v)} 
                for k, v in self.metadata.items()
            ])
            metadata_df.to_excel(writer, sheet_name='Metadata', index=False)
        
        print(f"Data exported to {filename}")
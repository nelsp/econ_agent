# simple_agent.py
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import os
from dotenv import load_dotenv
from new_fred_tools2 import FREDDataManager
import re
import ast
import matplotlib.pyplot as plt
import pandas as pd

load_dotenv()

manager = None

def initialize():
    global manager
    if manager is None:
        manager = FREDDataManager(api_key=os.getenv('FRED_API_KEY'))
    return manager

def list_series_tool(input_str):
    initialize()
    return f"Available series: {list(manager.data.columns)}"

def fetch_series_tool(input_str):
    initialize()  # Use existing persistent state
    series_match = re.search(r'series_ids=\[([^\]]+)\]', input_str)
    if not series_match:
        return "ERROR: No series_ids found. Format: series_ids=[\"SERIES_ID\"]"
    series_str = '[' + series_match.group(1) + ']'
    try:
        series_ids = ast.literal_eval(series_str)
    except:
        return "ERROR: Invalid series list format"
    
    # Parse start_date - more flexible parsing
    start_date = None
    start_match = re.search(r'start_date="([^"]*)"', input_str)
    if start_match:
        start_date = start_match.group(1)
        if start_date == "first":
            start_date = None
    else:
        # Try without quotes
        start_match = re.search(r'start_date=([^\s,]+)', input_str)
        if start_match:
            start_date = start_match.group(1).strip('"\'')
            if start_date == "first":
                start_date = None
    
    # Parse end_date - more flexible parsing
    end_date = None
    end_match = re.search(r'end_date="([^"]*)"', input_str)
    if end_match:
        end_date = end_match.group(1)
        if end_date == "latest":
            end_date = None
    else:
        # Try without quotes
        end_match = re.search(r'end_date=([^\s,]+)', input_str)
        if end_match:
            end_date = end_match.group(1).strip('"\'')
            if end_date == "latest":
                end_date = None
    
    # Parse normalize_frequency - can be string or dict
    normalize_frequency = None  # Changed from 'auto' to None to force explicit specification
    # Try to match dict format first: normalize_frequency={...}
    freq_dict_match = re.search(r'normalize_frequency=(\{[^}]+\})', input_str)
    if freq_dict_match:
        try:
            normalize_frequency = ast.literal_eval(freq_dict_match.group(1))
        except:
            return "ERROR: Invalid normalize_frequency dict format"
    else:
        # Try string format: normalize_frequency="monthly"
        freq_str_match = re.search(r'normalize_frequency="([^"]*)"', input_str)
        if freq_str_match:
            normalize_frequency = freq_str_match.group(1)
        else:
            # Try without quotes
            freq_str_match = re.search(r'normalize_frequency=([^\s,]+)', input_str)
            if freq_str_match:
                normalize_frequency = freq_str_match.group(1).strip('"\'')
    
    # Warn if normalize_frequency is missing (but don't fail, use 'auto' as fallback)
    if normalize_frequency is None:
        normalize_frequency = 'auto'
        warning = "WARNING: normalize_frequency not specified, using 'auto'. This may not match user's requested frequency.\n"
    else:
        warning = ""
    
    # Log what we're about to fetch
    print(f"[DEBUG] FetchSeries called with: series_ids={series_ids}, start_date={start_date}, end_date={end_date}, normalize_frequency={normalize_frequency}")
    
    try:
        df = manager.fetch_series(series_ids, start_date, end_date, normalize_frequency=normalize_frequency)
        date_range_info = ""
        frequency_info = ""
        if not df.empty:
            date_range_info = f"\nDate range in data: {df.index.min()} to {df.index.max()}"
            if start_date and df.index.min() > pd.to_datetime(start_date):
                date_range_info += f"\nWARNING: Data starts at {df.index.min()}, but you requested start_date={start_date}"
            if end_date and df.index.max() < pd.to_datetime(end_date):
                date_range_info += f"\nWARNING: Data ends at {df.index.max()}, but you requested end_date={end_date}"
            
            # Check actual frequency of the data
            for series_id in series_ids:
                if series_id in df.columns:
                    series_data = df[series_id].dropna()
                    if len(series_data) > 1:
                        # Calculate frequency from index
                        time_diffs = series_data.index.to_series().diff().dropna()
                        if len(time_diffs) > 0:
                            median_diff = time_diffs.median()
                            if median_diff.days <= 1:
                                actual_freq = "daily"
                            elif median_diff.days <= 7:
                                actual_freq = "weekly"
                            elif median_diff.days <= 35:
                                actual_freq = "monthly"
                            elif median_diff.days <= 100:
                                actual_freq = "quarterly"
                            else:
                                actual_freq = "annual"
                            
                            # Check if it matches requested frequency
                            requested_freq = normalize_frequency
                            if isinstance(normalize_frequency, dict):
                                requested_freq = normalize_frequency.get(series_id, 'auto')
                            
                            if requested_freq != 'auto' and requested_freq != 'native' and actual_freq != requested_freq:
                                frequency_info += f"\nERROR: {series_id} is {actual_freq} but you requested {requested_freq}. The data may have been merged with daily data. Use ToCSV with series_names to export at correct frequency."
                            else:
                                frequency_info += f"\n{series_id}: {actual_freq} (requested: {requested_freq})"
        
        return f"{warning}Successfully fetched {len(series_ids)} series. Shape: {df.shape}{date_range_info}{frequency_info}\nFirst few rows:\n{str(df.head())}\n\nNOTE: If data appears at wrong frequency, use ToCSV with series_names parameter to export at correct frequency."
    except Exception as e:
        import traceback
        return f"ERROR: {e}\nTraceback: {traceback.format_exc()}"

def apply_operation_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    op_match = re.search(r'operation="([^"]*)"', input_str)
    operation = op_match.group(1) if op_match else None
    if not operation:
        return "No operation"
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    
    try:
        result = manager.apply_operation(series1, series2, operation, new_name)
        return f"Applied {operation}: {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        import traceback
        return f"Error: {e}\nFull traceback: {traceback.format_exc()}"

def pct_change_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    periods_match = re.search(r'periods=(\d+)', input_str)
    periods = int(periods_match.group(1)) if periods_match else 1
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    if not new_name_match:
        new_name_match = re.search(r'new_name="?([^",\s]+)"?', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.pct_change(series_name, periods, new_name)
        return f"Pct change {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def visualize_tool(input_str):
    initialize()
    series_match = re.search(r'series_names=\[([^\]]+)\]', input_str)
    series_names = None
    if series_match:
        s_str = '[' + series_match.group(1) + ']'
        try:
            series_names = ast.literal_eval(s_str)
        except:
            pass
    type_match = re.search(r'chart_type="([^"]*)"', input_str)
    chart_type = type_match.group(1) if type_match else 'line'
    title_match = re.search(r'title="([^"]*)"', input_str)
    title = title_match.group(1) if title_match else None
    dual_axis_match = re.search(r'dual_axis=(True|False)', input_str)
    dual_axis = dual_axis_match.group(1) == 'True' if dual_axis_match else False
    try:
        fig = manager.visualize(series_names=series_names, chart_type=chart_type, title=title, dual_axis=dual_axis)
        fig.savefig('chart.png')
        plt.close(fig)
        return f"Chart saved to chart.png with title '{title}'"
    except Exception as e:
        return f"Error: {e}"

def log_transform_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.log_transform(series_name, new_name)
        return f"Log transform applied: {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        import traceback
        return f"Error: {e}\nFull traceback: {traceback.format_exc()}"

def summary_table_tool(input_str):
    initialize()
    series_match = re.search(r'series_names=\[([^\]]+)\]', input_str)
    series_names = None
    if series_match:
        s_str = '[' + series_match.group(1) + ']'
        try:
            series_names = ast.literal_eval(s_str)
        except:
            pass
    try:
        stats = manager.summary_statistics(series_names)
        return str(stats)
    except Exception as e:
        return f"Error: {e}"

def annualize_return_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    periods_match = re.search(r'periods_per_year=(\d+\.?\d*)', input_str)
    periods_per_year = float(periods_match.group(1)) if periods_match else 12.0
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    if not new_name_match:
        new_name_match = re.search(r'new_name="?([^",\s]+)"?', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.annualize_return(series_name, periods_per_year, new_name)
        return f"Annualized return {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def lag_series_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    periods_match = re.search(r'periods=(-?\d+)', input_str)
    periods = int(periods_match.group(1)) if periods_match else 1
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    if not new_name_match:
        new_name_match = re.search(r'new_name="?([^",\s]+)"?', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.lag_series(series_name, periods, new_name)
        return f"Lagged series {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def moving_average_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    window_match = re.search(r'window=(\d+)', input_str)
    window = int(window_match.group(1)) if window_match else 12
    ma_type_match = re.search(r'ma_type="([^"]*)"', input_str)
    ma_type = ma_type_match.group(1) if ma_type_match else 'simple'
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    if not new_name_match:
        new_name_match = re.search(r'new_name="?([^",\s]+)"?', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.moving_average(series_name, window, ma_type, new_name)
        return f"Moving average {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def year_over_year_tool(input_str):
    initialize()
    name_match = re.search(r'series_name="([^"]*)"', input_str)
    series_name = name_match.group(1) if name_match else None
    if not series_name:
        return "No series_name"
    new_name_match = re.search(r'new_name="([^"]*)"', input_str)
    if not new_name_match:
        new_name_match = re.search(r'new_name="?([^",\s]+)"?', input_str)
    new_name = new_name_match.group(1) if new_name_match else None
    try:
        result = manager.year_over_year(series_name, new_name)
        return f"Year-over-year change {new_name or 'new series'}. Head: {str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def linear_regression_tool(input_str):
    initialize()
    y_match = re.search(r'y_series="([^"]*)"', input_str)
    y_series = y_match.group(1) if y_match else None
    if not y_series:
        return "No y_series"
    
    x_match = re.search(r'x_series=\[([^\]]+)\]', input_str)
    x_series = None
    if x_match:
        x_str = '[' + x_match.group(1) + ']'
        try:
            x_series = ast.literal_eval(x_str)
        except:
            pass
    if not x_series:
        x_single_match = re.search(r'x_series="([^"]*)"', input_str)
        if x_single_match:
            x_series = x_single_match.group(1)
    
    include_constant_match = re.search(r'include_constant=(true|false)', input_str)
    include_constant = include_constant_match.group(1) == 'true' if include_constant_match else True
    
    try:
        results = manager.linear_regression(y_series, x_series, include_constant)
        return f"Linear regression results: {results}"
    except Exception as e:
        return f"Error: {e}"

def correlation_matrix_tool(input_str):
    initialize()
    series_match = re.search(r'series_names=\[([^\]]+)\]', input_str)
    series_names = None
    if series_match:
        s_str = '[' + series_match.group(1) + ']'
        try:
            series_names = ast.literal_eval(s_str)
        except:
            pass
    try:
        corr_matrix = manager.correlation_matrix(series_names)
        return f"Correlation matrix:\n{str(corr_matrix)}"
    except Exception as e:
        return f"Error: {e}"

def add_series_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    
    # Enhanced new_name parsing
    new_name = None
    new_name_match = re.search(r'new_name\s*=\s*"([^"]+)"', input_str)
    if new_name_match:
        new_name = new_name_match.group(1)
    else:
        new_name_match = re.search(r"new_name\s*=\s*'([^']+)'", input_str)
        if new_name_match:
            new_name = new_name_match.group(1)
        else:
            new_name_match = re.search(r'new_name\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)', input_str)
            if new_name_match:
                new_name = new_name_match.group(1)
    
    print(f"[DEBUG] add_series_tool parsed: series1={series1}, series2={series2}, new_name={new_name}")
    
    try:
        result = manager.add_series(series1, series2, new_name)
        actual_name = result.name if hasattr(result, 'name') else new_name
        return f"Successfully created series '{actual_name}'. Head:\n{str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def subtract_series_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    
    # Enhanced new_name parsing
    new_name = None
    new_name_match = re.search(r'new_name\s*=\s*"([^"]+)"', input_str)
    if new_name_match:
        new_name = new_name_match.group(1)
    else:
        new_name_match = re.search(r"new_name\s*=\s*'([^']+)'", input_str)
        if new_name_match:
            new_name = new_name_match.group(1)
        else:
            new_name_match = re.search(r'new_name\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)', input_str)
            if new_name_match:
                new_name = new_name_match.group(1)
    
    print(f"[DEBUG] subtract_series_tool parsed: series1={series1}, series2={series2}, new_name={new_name}")
    
    try:
        result = manager.subtract_series(series1, series2, new_name)
        actual_name = result.name if hasattr(result, 'name') else new_name
        return f"Successfully created series '{actual_name}'. Head:\n{str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def multiply_series_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    
    # Enhanced new_name parsing
    new_name = None
    new_name_match = re.search(r'new_name\s*=\s*"([^"]+)"', input_str)
    if new_name_match:
        new_name = new_name_match.group(1)
    else:
        new_name_match = re.search(r"new_name\s*=\s*'([^']+)'", input_str)
        if new_name_match:
            new_name = new_name_match.group(1)
        else:
            new_name_match = re.search(r'new_name\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)', input_str)
            if new_name_match:
                new_name = new_name_match.group(1)
    
    print(f"[DEBUG] multiply_series_tool parsed: series1={series1}, series2={series2}, new_name={new_name}")
    
    try:
        result = manager.multiply_series(series1, series2, new_name)
        actual_name = result.name if hasattr(result, 'name') else new_name
        return f"Successfully created series '{actual_name}'. Head:\n{str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

def divide_series_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    
    # Enhanced new_name parsing with multiple fallback patterns
    new_name = None
    # Try quoted format first: new_name="tot_gov_debt"
    new_name_match = re.search(r'new_name\s*=\s*"([^"]+)"', input_str)
    if new_name_match:
        new_name = new_name_match.group(1)
    else:
        # Try single quotes: new_name='tot_gov_debt'
        new_name_match = re.search(r"new_name\s*=\s*'([^']+)'", input_str)
        if new_name_match:
            new_name = new_name_match.group(1)
        else:
            # Try unquoted: new_name=tot_gov_debt
            new_name_match = re.search(r'new_name\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)', input_str)
            if new_name_match:
                new_name = new_name_match.group(1)
    
    # Debug output
    print(f"[DEBUG] divide_series_tool parsed: series1={series1}, series2={series2}, new_name={new_name}")
    
    try:
        result = manager.divide_series(series1, series2, new_name)
        actual_name = result.name if hasattr(result, 'name') else new_name
        return f"Successfully created series '{actual_name}' by dividing {series1} by {series2}. Head:\n{str(result.head())}"
    except Exception as e:
        import traceback
        return f"Error: {e}\nTraceback: {traceback.format_exc()}"

def to_csv_tool(input_str):
    initialize()
    filename_match = re.search(r'filename="([^"]*)"', input_str)
    if not filename_match:
        filename_match = re.search(r'filename=([^\s,]+)', input_str)
    filename = filename_match.group(1).strip('"\'') if filename_match else 'fred_data.csv'
    
    # Parse series_names if specified (optional filter)
    series_names = None
    series_match = re.search(r'series_names=\[([^\]]+)\]', input_str)
    if series_match:
        s_str = '[' + series_match.group(1) + ']'
        try:
            series_names = ast.literal_eval(s_str)
        except:
            pass
    
    # Parse date range if specified (optional filter)
    start_date = None
    end_date = None
    start_match = re.search(r'start_date="([^"]*)"', input_str)
    if start_match:
        start_date = start_match.group(1)
    end_match = re.search(r'end_date="([^"]*)"', input_str)
    if end_match:
        end_date = end_match.group(1)
        if end_date == "latest":
            end_date = None
    
    # Parse target frequency if specified (for resampling)
    target_frequency = None
    freq_match = re.search(r'target_frequency="([^"]*)"', input_str)
    if freq_match:
        target_frequency = freq_match.group(1)
    
    try:
        # Filter data if series_names or dates specified
        export_data = manager.data.copy()
        if series_names:
            # Only export requested series
            available_series = [s for s in series_names if s in export_data.columns]
            if not available_series:
                return f"Error: None of the requested series {series_names} found in data. Available: {list(export_data.columns)}"
            export_data = export_data[available_series]
            if len(available_series) < len(series_names):
                missing = [s for s in series_names if s not in available_series]
                return f"Warning: Some series not found: {missing}. Exporting available series: {available_series}"
        
        # Resample each series to its target frequency before exporting
        # This ensures monthly data is exported as monthly, not daily
        resampled_series = {}
        for col in export_data.columns:
            series = export_data[col].dropna()
            if len(series) == 0:
                continue
                
            # Determine target frequency
            target_freq_code = None
            if target_frequency:
                # Use explicitly specified frequency
                freq_map = {'daily': 'D', 'monthly': 'M', 'quarterly': 'Q', 'annual': 'A'}
                target_freq_code = freq_map.get(target_frequency.lower(), target_frequency)
            elif col in manager.metadata.get('series_info', {}):
                # Use stored target frequency from metadata
                target_freq = manager.metadata['series_info'][col].get('target_frequency')
                if target_freq:
                    target_freq_code = target_freq
            
            if target_freq_code:
                # Resample to target frequency (use last value for downsampling, mean for aggregation)
                # For monthly, we want the last value of each month
                resampled = series.resample(target_freq_code).last()
                resampled_series[col] = resampled
            else:
                # No target frequency specified, use data as-is but drop NaN
                resampled_series[col] = series
        
        # Create new dataframe with resampled series
        if resampled_series:
            # Find common index (union of all resampled series indices)
            all_indices = set()
            for series in resampled_series.values():
                all_indices.update(series.index)
            common_index = pd.Index(sorted(all_indices))
            
            # Create dataframe with resampled data
            export_data = pd.DataFrame(index=common_index)
            for col, series in resampled_series.items():
                export_data[col] = series.reindex(common_index)
        
        if start_date or end_date:
            # Filter by date range
            if start_date:
                export_data = export_data[export_data.index >= pd.to_datetime(start_date)]
            if end_date:
                export_data = export_data[export_data.index <= pd.to_datetime(end_date)]
        
        # Drop rows where all requested series are NaN
        if series_names:
            export_data = export_data.dropna(subset=available_series, how='all')
        
        export_data.to_csv(filename)
        return f"Data exported to {filename}. Shape: {export_data.shape}, Series: {list(export_data.columns)}, Date range: {export_data.index.min()} to {export_data.index.max()}"
    except Exception as e:
        import traceback
        return f"Error: {e}\nTraceback: {traceback.format_exc()}"

def to_excel_tool(input_str):
    initialize()
    filename_match = re.search(r'filename="([^"]*)"', input_str)
    filename = filename_match.group(1) if filename_match else 'fred_data.xlsx'
    try:
        manager.to_excel(filename)
        return f"Data exported to {filename}"
    except Exception as e:
        return f"Error: {e}"

def power_series_tool(input_str):
    initialize()
    s1_str_match = re.search(r'series1="([^"]*)"', input_str)
    if s1_str_match:
        series1 = s1_str_match.group(1)
    else:
        s1_num_match = re.search(r'series1=(\d+\.?\d*)', input_str)
        if s1_num_match:
            series1 = float(s1_num_match.group(1))
        else:
            return "No series1"
    
    s2_str_match = re.search(r'series2="([^"]*)"', input_str)
    if s2_str_match:
        series2 = s2_str_match.group(1)
    else:
        s2_num_match = re.search(r'series2=(\d+\.?\d*)', input_str)
        if s2_num_match:
            series2 = float(s2_num_match.group(1))
        else:
            return "No series2"
    
    # Enhanced new_name parsing
    new_name = None
    new_name_match = re.search(r'new_name\s*=\s*"([^"]+)"', input_str)
    if new_name_match:
        new_name = new_name_match.group(1)
    else:
        new_name_match = re.search(r"new_name\s*=\s*'([^']+)'", input_str)
        if new_name_match:
            new_name = new_name_match.group(1)
        else:
            new_name_match = re.search(r'new_name\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)', input_str)
            if new_name_match:
                new_name = new_name_match.group(1)
    
    print(f"[DEBUG] power_series_tool parsed: series1={series1}, series2={series2}, new_name={new_name}")
    
    try:
        result = manager.power_series(series1, series2, new_name)
        actual_name = result.name if hasattr(result, 'name') else new_name
        return f"Successfully created series '{actual_name}'. Head:\n{str(result.head())}"
    except Exception as e:
        return f"Error: {e}"

tools = [
    Tool(
        name="ListSeries",
        func=list_series_tool,
        description="List available series in the database. No input needed."
    ),
    Tool(
        name="FetchSeries",
        func=fetch_series_tool,
        description="""Fetch series from FRED if not already in database. 
            Input format: series_ids=["UNRATE", "GDP"], start_date="2020-01-01", end_date="2024-12-31", normalize_frequency=...

        CRITICAL REQUIREMENTS:
            - normalize_frequency is REQUIRED. If user requests "monthly data", use normalize_frequency="monthly"
            - start_date is REQUIRED when user specifies a date range. Use exact date format "YYYY-MM-DD"
            - end_date is REQUIRED when user specifies an end date. Use "latest" for most recent, or exact date "YYYY-MM-DD"

        Parameters:
            - series_ids: List of FRED series IDs (REQUIRED)
            - start_date: Start date in "YYYY-MM-DD" format, or "first" for earliest available (REQUIRED if user specifies)
            - end_date: End date in "YYYY-MM-DD" format, or "latest" for most recent (REQUIRED if user specifies)
            - normalize_frequency (REQUIRED): Frequency specification:
            * When user requests "monthly data" -> use normalize_frequency="monthly"
            * When user requests "quarterly data" -> use normalize_frequency="quarterly"
            * When user requests "daily data" -> use normalize_frequency="daily"
            * Per-variable dict: {"GDP": "quarterly", "UNRATE": "monthly", "DGS10": "monthly"}
            * Single string for all: "monthly", "quarterly", "annual", "daily", "native", or "auto"
            * If user says "monthly data for X and Y", use normalize_frequency="monthly" for BOTH

        Examples:
            - User: "monthly data for CPIAUCSL from 2025-08-12 to latest"
              -> series_ids=["CPIAUCSL"], start_date="2025-08-12", end_date="latest", normalize_frequency="monthly"
            - User: "monthly data for DGS10 and CPIAUCSL from 2025-08-12 to latest"
              -> series_ids=["DGS10", "CPIAUCSL"], start_date="2025-08-12", end_date="latest", normalize_frequency="monthly"
            - series_ids=["GDP", "GNPC96"], start_date="2020-01-01", end_date="2024-12-31", normalize_frequency={"GDP": "quarterly", "GNPC96": "quarterly"}
"""
    ),
    Tool(
        name="ApplyOperation",
        func=apply_operation_tool,
        description="Apply operation +, -, *, /, ^ between series or constant. Input: series1=\"GDP\", series2=2, operation=\"^\", new_name=\"gdp_squared\""
    ),
    Tool(
        name="PctChange",
        func=pct_change_tool,
        description="Calculate pct change. Input: series_name=\"GDP\", periods=1, new_name=\"gdp_growth\""
    ),
    Tool(
        name="LogTransform",
        func=log_transform_tool,
        description="Calculate natural logarithm of a series. Input: series_name=\"GDP\", new_name=\"log_gdp\""
    ),
    Tool(
        name="AnnualizeReturn",
        func=annualize_return_tool,
        description="Calculate annualized returns. Input: series_name=\"GDP\", periods_per_year=12, new_name=\"annual_gdp\""
    ),
    Tool(
        name="LagSeries",
        func=lag_series_tool,
        description="Create lagged/led version of series. Input: series_name=\"GDP\", periods=1, new_name=\"gdp_lag1\""
    ),
    Tool(
        name="MovingAverage",
        func=moving_average_tool,
        description="Calculate moving average. Input: series_name=\"GDP\", window=12, ma_type=\"simple\", new_name=\"gdp_ma12\""
    ),
    Tool(
        name="YearOverYear",
        func=year_over_year_tool,
        description="Calculate year-over-year percentage change. Input: series_name=\"GDP\", new_name=\"gdp_yoy\""
    ),
    Tool(
        name="LinearRegression",
        func=linear_regression_tool,
        description="Perform linear regression analysis. Input: y_series=\"UNRATE\", x_series=[\"GDP\"], include_constant=true"
    ),
    Tool(
        name="CorrelationMatrix",
        func=correlation_matrix_tool,
        description="Calculate correlation matrix. Input: series_names=[\"GDP\", \"UNRATE\"] or omit for all"
    ),
    Tool(
        name="AddSeries",
        func=add_series_tool,
        description="Add two series or series and constant. Input: series1=\"GDP\", series2=\"CONSUMPTION\", new_name=\"total_demand\""
    ),
    Tool(
        name="SubtractSeries",
        func=subtract_series_tool,
        description="Subtract two series or series and constant. Input: series1=\"GDP\", series2=100, new_name=\"adj_gdp\""
    ),
    Tool(
        name="MultiplySeries",
        func=multiply_series_tool,
        description="Multiply two series or series and constant. Input: series1=\"GDP\", series2=1.02, new_name=\"inflated_gdp\""
    ),
    Tool(
        name="DivideSeries",
        func=divide_series_tool,
        description="Divide two series or series and constant. ALWAYS provide new_name parameter. Input format: series1=\"GDP\", series2=1000, new_name=\"gdp_trillions\". Example: series1=\"FGDEBTN\", series2=1000, new_name=\"tot_gov_debt\""
    ),
    Tool(
        name="PowerSeries",
        func=power_series_tool,
        description="Raise series to a power (series1^series2). Input: series1=\"GDP\", series2=2, new_name=\"gdp_squared\""
    ),
    Tool(
        name="Visualize",
        func=visualize_tool,
        description="Visualize data and save chart. Input: series_names=[\"GDP\", \"UNRATE\"], chart_type=\"line\", title=\"Chart Title\", dual_axis=True (optional, for series with very different scales). Note: dual_axis automatically enabled when scale difference >100x"
    ),
    Tool(
        name="SummaryTable",
        func=summary_table_tool,
        description="Get summary statistics table. Input: series_names=[\"GDP\"] or omit for all"
    ),
    Tool(
        name="ToCSV",
        func=to_csv_tool,
        description="""Export data to CSV file. Automatically resamples each series to its target frequency (monthly, quarterly, etc.) before exporting.
            Input format: filename="data.csv", series_names=["SERIES1", "SERIES2"] (optional), start_date="YYYY-MM-DD" (optional), end_date="YYYY-MM-DD" (optional)
            
            Parameters:
            - filename: Output filename (default: "fred_data.csv")
            - series_names: Optional list of series to export (exports all if omitted). If specified, only these series will be exported.
            - start_date: Optional start date filter (YYYY-MM-DD format)
            - end_date: Optional end date filter (YYYY-MM-DD format, or "latest")
            - target_frequency: Optional override frequency for resampling (e.g., "monthly", "quarterly")
            
            Note: The tool automatically resamples each series to its stored target frequency from metadata. 
            If you requested "monthly data" when fetching, the series will be exported at monthly frequency.
            
            Examples:
            - filename="output.csv" (exports all data at their target frequencies)
            - filename="output.csv", series_names=["CPIAUCSL", "DGS10"] (exports only these series, resampled to their target frequencies)
            - filename="output.csv", series_names=["CPIAUCSL", "DGS10"], start_date="2025-08-12", end_date="latest" (exports filtered data)
"""
    ),
    Tool(
        name="ToExcel",
        func=to_excel_tool,
        description="Export data to Excel file. Input: filename=\"data.xlsx\" or omit for default"
    ),
]

llm = ChatOpenAI(
    model="grok-3",
    api_key=os.getenv('XAI_API_KEY'),
    base_url="https://api.x.ai/v1"
)

prompt = PromptTemplate.from_template("""
You are an economic research agent using FREDDataManager.
First, use ListSeries to check available series in the database.
If the requested variable is already in the database, do not fetch it again. Only fetch if not present.
Then perform any manipulations and store new variables.

CRITICAL REQUIREMENTS - READ CAREFULLY:

1. FREQUENCY SPECIFICATION (MANDATORY):
   - When user requests "monthly data" -> ALWAYS use normalize_frequency="monthly" in FetchSeries
   - When user requests "quarterly data" -> ALWAYS use normalize_frequency="quarterly" in FetchSeries
   - When user requests "daily data" -> ALWAYS use normalize_frequency="daily" in FetchSeries
   - If user says "monthly data for X and Y", use normalize_frequency="monthly" for BOTH series
   - NEVER use "auto" when user explicitly requests a frequency
   - Format: normalize_frequency="monthly" (for all) or normalize_frequency={{"SERIES1": "monthly", "SERIES2": "monthly"}}

2. DATE RANGE SPECIFICATION (MANDATORY):
   - When user specifies a start date (e.g., "from 2025-08-12"), ALWAYS include start_date="2025-08-12" in FetchSeries
   - When user says "to latest", use end_date="latest" in FetchSeries
   - When user specifies an end date, use end_date="YYYY-MM-DD" in FetchSeries
   - Format dates exactly as "YYYY-MM-DD" (e.g., "2025-08-12", not "2025/08/12" or "Aug 12, 2025")
   - If user says "from 2025-08-12 to latest", use: start_date="2025-08-12", end_date="latest"

3. When creating new variables with operations (add, subtract, multiply, divide, power):
   - ALWAYS provide the new_name parameter with a descriptive name
   - Use the format: series1="SERIES_NAME", series2=1000, new_name="descriptive_name"
   - Example: To create tot_gov_debt from FGDEBTN/1000, use:
     series1="FGDEBTN", series2=1000, new_name="tot_gov_debt"

4. CSV EXPORT:
   - When user requests CSV with specific series, use ToCSV tool with series_names parameter
   - The ToCSV tool automatically resamples each series to its target frequency before exporting
   - Always use: filename="output.csv", series_names=["SERIES1", "SERIES2"] to export only requested series
   - Example: filename="data.csv", series_names=["CPIAUCSL", "DGS10"], start_date="2025-08-12", end_date="latest"

EXAMPLE WORKFLOW:
User: "get the monthly data for CPIAUCSL from 2025-08-12 to latest and monthly data for DGS10 from 2025-08-12 to latest. do not create a chart. just write the requested data for just DGS10 and CPIAUCSL to a .csv file."

Steps:
1. ListSeries (check what's available)
2. FetchSeries with: series_ids=["CPIAUCSL", "DGS10"], start_date="2025-08-12", end_date="latest", normalize_frequency="monthly"
3. ToCSV with filename="output.csv"

The input specifies, for example: List of variables ["UNRATE", "GDP"] start date "2020-01-01" end date "2024-12-31" (use "first" or "latest" for bounds).
Then transformations: e.g., create 'adjdebt' as GFDEBTN divided by 1000 (use DivideSeries with new_name="adjdebt").
For log transformations, use LogTransform tool.
Finally, output as chart (use Visualize) or table (use SummaryTable) or CSV (use ToCSV).

Call FetchSeries only if needed, after checking with ListSeries, then apply transformations, then output.

Tools: {tools}

Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
""")

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

if __name__ == "__main__":
    initialize()  # Load or create manager
    
    if not manager.data.empty:
        print("="*80)
        print("EXISTING FRED DATA")
        print("="*80)
        print(f"Data shape: {manager.data.shape}")
        print(f"Date range: {manager.data.index.min()} to {manager.data.index.max()}")
        print(f"Available series: {list(manager.data.columns)}")
        print("\nDetails for each series:")
        for col in manager.data.columns:
            print(f"\n{col}:")
            print("First 3 rows:")
            print(manager.data[col].head(3))
            print("Last 3 rows:")
            print(manager.data[col].tail(3))
        print("="*80)
    else:
        print("No existing data in database.")
        print("="*80)
    
    # Prompt for deletions
    delete_input = input("Enter series names to delete (comma-separated) or press Enter to skip: ").strip()
    if delete_input:
        to_delete = [s.strip() for s in delete_input.split(',')]
        for s in to_delete:
            try:
                manager.delete_series(s)
                print(f"Deleted {s}")
            except ValueError as e:
                print(str(e))
    
    print("\nEnter your request (or 'quit' to exit):")
    
    try:
        user_input = input("> ").strip()
        
        while user_input.lower() != 'quit':
            if user_input:
                print("\n" + "="*80)
                print("PROCESSING REQUEST")
                print("="*80)
                result = agent_executor.invoke({"input": user_input})
                print("\n" + "="*80)
                print("RESULT")
                print("="*80)
                print(result['output'])
                print("="*80)
            
            print("\nEnter your next request (or 'quit' to exit):")
            user_input = input("> ").strip()
        
        print("Goodbye!")
        
    except (EOFError, KeyboardInterrupt):
        print("\n\nInteractive mode not available or interrupted.")
        print("To use this script interactively, run it in a terminal/command prompt.")

# retrieve prices for SP500, VIXCLS, VXVCLS for the date range 2025-06-30 to 2026-03-02 and write it to a .csv file called "prices_20260302.csv" 
        
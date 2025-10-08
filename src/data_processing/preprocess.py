"""
Data Processing Module
Handles data loading, cleaning, and preprocessing.
"""

import pandas as pd
import numpy as np
from typing import Optional, List
from pathlib import Path


class DataProcessor:
    """
    Process and clean data for ESCI analysis.
    """
    
    def __init__(self):
        self.data = None
        self.processed_data = None
    
    def load_csv(
        self,
        file_path: str,
        date_column: Optional[str] = None,
        encoding: str = 'utf-8'
    ) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to CSV file
            date_column: Name of date column to parse
            encoding: File encoding
            
        Returns:
            Loaded DataFrame
        """
        parse_dates = [date_column] if date_column else None
        
        self.data = pd.read_csv(
            file_path,
            encoding=encoding,
            parse_dates=parse_dates
        )
        
        print(f"Loaded {len(self.data)} rows from {file_path}")
        return self.data
    
    def clean_text(
        self,
        df: pd.DataFrame,
        text_column: str,
        remove_urls: bool = True,
        remove_special_chars: bool = True,
        lowercase: bool = True
    ) -> pd.DataFrame:
        """
        Clean text data.
        
        Args:
            df: Input DataFrame
            text_column: Name of text column
            remove_urls: Remove URLs from text
            remove_special_chars: Remove special characters
            lowercase: Convert to lowercase
            
        Returns:
            DataFrame with cleaned text
        """
        df_copy = df.copy()
        
        # Remove null values
        df_copy[text_column] = df_copy[text_column].fillna('')
        
        # Convert to string
        df_copy[text_column] = df_copy[text_column].astype(str)
        
        if lowercase:
            df_copy[text_column] = df_copy[text_column].str.lower()
        
        if remove_urls:
            import re
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            df_copy[text_column] = df_copy[text_column].str.replace(url_pattern, '', regex=True)
        
        if remove_special_chars:
            df_copy[text_column] = df_copy[text_column].str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)
        
        # Remove extra whitespace
        df_copy[text_column] = df_copy[text_column].str.strip().str.replace(r'\s+', ' ', regex=True)
        
        return df_copy
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = 'drop',
        fill_value: Optional[any] = None,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Handle missing values.
        
        Args:
            df: Input DataFrame
            strategy: 'drop', 'fill', 'forward_fill', 'backward_fill'
            fill_value: Value to fill with (if strategy='fill')
            columns: Specific columns to process
            
        Returns:
            DataFrame with handled missing values
        """
        df_copy = df.copy()
        
        if columns is None:
            columns = df_copy.columns.tolist()
        
        if strategy == 'drop':
            df_copy = df_copy.dropna(subset=columns)
        elif strategy == 'fill':
            df_copy[columns] = df_copy[columns].fillna(fill_value)
        elif strategy == 'forward_fill':
            df_copy[columns] = df_copy[columns].fillna(method='ffill')
        elif strategy == 'backward_fill':
            df_copy[columns] = df_copy[columns].fillna(method='bfill')
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return df_copy
    
    def aggregate_by_date(
        self,
        df: pd.DataFrame,
        date_column: str,
        value_columns: List[str],
        freq: str = 'D',
        agg_func: str = 'mean'
    ) -> pd.DataFrame:
        """
        Aggregate data by date.
        
        Args:
            df: Input DataFrame
            date_column: Name of date column
            value_columns: Columns to aggregate
            freq: Frequency (D, W, M, etc.)
            agg_func: Aggregation function (mean, sum, median, etc.)
            
        Returns:
            Aggregated DataFrame
        """
        df_copy = df.copy()
        
        # Ensure date column is datetime
        df_copy[date_column] = pd.to_datetime(df_copy[date_column])
        
        # Set as index
        df_copy.set_index(date_column, inplace=True)
        
        # Resample and aggregate
        if agg_func == 'mean':
            result = df_copy[value_columns].resample(freq).mean()
        elif agg_func == 'sum':
            result = df_copy[value_columns].resample(freq).sum()
        elif agg_func == 'median':
            result = df_copy[value_columns].resample(freq).median()
        elif agg_func == 'count':
            result = df_copy[value_columns].resample(freq).count()
        else:
            raise ValueError(f"Unknown aggregation function: {agg_func}")
        
        result.reset_index(inplace=True)
        
        return result
    
    def save_processed_data(
        self,
        df: pd.DataFrame,
        output_path: str,
        index: bool = False
    ):
        """
        Save processed data to file.
        
        Args:
            df: DataFrame to save
            output_path: Output file path
            index: Whether to save index
        """
        # Create directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_path, index=index)
        print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    # Example usage
    processor = DataProcessor()
    
    # Create sample data
    sample_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=30),
        'review_text': [
            'This product is AMAZING!!! http://example.com',
            'Terrible quality... #disappointed',
            None,
            'Okay product, nothing special',
        ] * 7 + ['Good value'] * 2,
        'sales': np.random.randint(50, 200, 30)
    })
    
    # Clean text
    cleaned = processor.clean_text(sample_data, 'review_text')
    print("\nCleaned text:")
    print(cleaned['review_text'].head())
    
    # Handle missing values
    cleaned = processor.handle_missing_values(cleaned, strategy='fill', fill_value='')
    
    # Aggregate by week
    weekly = processor.aggregate_by_date(
        cleaned,
        'date',
        ['sales'],
        freq='W',
        agg_func='mean'
    )
    print("\nWeekly aggregation:")
    print(weekly.head())

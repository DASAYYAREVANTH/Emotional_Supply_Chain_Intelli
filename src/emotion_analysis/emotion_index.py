"""
Emotion Index Calculator
Computes numerical emotion indices from emotion scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime


class EmotionIndexCalculator:
    """
    Calculates emotion index from emotion scores.
    
    The emotion index is a weighted score that represents the overall
    emotional sentiment, ranging from -1 (very negative) to +1 (very positive).
    """
    
    DEFAULT_WEIGHTS = {
        'joy': 1.0,
        'love': 0.9,
        'surprise': 0.3,
        'sadness': -0.7,
        'fear': -0.8,
        'anger': -1.0,
        'neutral': 0.0
    }
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize the emotion index calculator.
        
        Args:
            weights: Custom weights for emotions. If None, uses defaults.
        """
        self.weights = weights if weights is not None else self.DEFAULT_WEIGHTS
    
    def calculate_single(self, emotion_scores: Dict[str, float]) -> float:
        """
        Calculate emotion index for a single set of emotion scores.
        
        Args:
            emotion_scores: Dictionary with emotion names and scores
            
        Returns:
            Emotion index value between -1 and 1
        """
        weighted_sum = 0.0
        total_weight = 0.0
        
        for emotion, score in emotion_scores.items():
            if emotion in self.weights and emotion != 'dominant_emotion':
                weight = self.weights[emotion]
                weighted_sum += score * weight
                total_weight += abs(weight)
        
        # Normalize to [-1, 1] range
        if total_weight > 0:
            emotion_index = weighted_sum / total_weight
        else:
            emotion_index = 0.0
        
        return np.clip(emotion_index, -1.0, 1.0)
    
    def calculate_dataframe(
        self,
        df: pd.DataFrame,
        emotion_prefix: str = "emotion_",
        output_column: str = "emotion_index"
    ) -> pd.DataFrame:
        """
        Calculate emotion index for each row in a DataFrame.
        
        Args:
            df: DataFrame with emotion score columns
            emotion_prefix: Prefix of emotion columns
            output_column: Name for the output emotion index column
            
        Returns:
            DataFrame with added emotion index column
        """
        df_copy = df.copy()
        
        # Get emotion columns
        emotion_cols = [
            col for col in df.columns
            if col.startswith(emotion_prefix)
            and not col.endswith('dominant')
        ]
        
        # Calculate emotion index for each row
        indices = []
        for _, row in df_copy.iterrows():
            emotion_scores = {
                col.replace(emotion_prefix, ''): row[col]
                for col in emotion_cols
            }
            index = self.calculate_single(emotion_scores)
            indices.append(index)
        
        df_copy[output_column] = indices
        
        return df_copy
    
    def calculate_time_series(
        self,
        df: pd.DataFrame,
        date_column: str,
        emotion_prefix: str = "emotion_",
        aggregation: str = "mean",
        resample_freq: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Calculate emotion index time series.
        
        Args:
            df: DataFrame with emotions and dates
            date_column: Name of the date column
            emotion_prefix: Prefix of emotion columns
            aggregation: Aggregation method (mean, median, sum)
            resample_freq: Resampling frequency (D, W, M, etc.)
            
        Returns:
            DataFrame with time-indexed emotion indices
        """
        # Calculate emotion index for each row
        df_with_index = self.calculate_dataframe(df, emotion_prefix)
        
        # Ensure date column is datetime
        df_with_index[date_column] = pd.to_datetime(df_with_index[date_column])
        
        # Set date as index
        df_indexed = df_with_index.set_index(date_column)
        
        # Resample if specified
        if resample_freq:
            if aggregation == "mean":
                result = df_indexed['emotion_index'].resample(resample_freq).mean()
            elif aggregation == "median":
                result = df_indexed['emotion_index'].resample(resample_freq).median()
            elif aggregation == "sum":
                result = df_indexed['emotion_index'].resample(resample_freq).sum()
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")
        else:
            result = df_indexed['emotion_index']
        
        return pd.DataFrame(result)
    
    def calculate_rolling_index(
        self,
        df: pd.DataFrame,
        window: int = 7,
        min_periods: int = 1
    ) -> pd.Series:
        """
        Calculate rolling emotion index.
        
        Args:
            df: DataFrame with emotion_index column
            window: Rolling window size
            min_periods: Minimum observations in window
            
        Returns:
            Series with rolling emotion index
        """
        if 'emotion_index' not in df.columns:
            raise ValueError("DataFrame must have 'emotion_index' column")
        
        rolling_index = df['emotion_index'].rolling(
            window=window,
            min_periods=min_periods
        ).mean()
        
        return rolling_index
    
    def get_emotion_trends(
        self,
        df: pd.DataFrame,
        date_column: str,
        window: int = 7
    ) -> Dict[str, any]:
        """
        Analyze emotion trends over time.
        
        Args:
            df: DataFrame with emotions and dates
            date_column: Name of the date column
            window: Window size for trend calculation
            
        Returns:
            Dictionary with trend statistics
        """
        # Calculate time series
        ts = self.calculate_time_series(df, date_column, resample_freq='D')
        
        # Calculate statistics
        trends = {
            'current_index': ts['emotion_index'].iloc[-1] if len(ts) > 0 else 0,
            'mean_index': ts['emotion_index'].mean(),
            'std_index': ts['emotion_index'].std(),
            'min_index': ts['emotion_index'].min(),
            'max_index': ts['emotion_index'].max(),
            'trend_direction': self._calculate_trend_direction(ts['emotion_index']),
            'volatility': ts['emotion_index'].std() / abs(ts['emotion_index'].mean())
            if ts['emotion_index'].mean() != 0 else 0
        }
        
        # Calculate rolling average
        if len(ts) >= window:
            trends['rolling_avg'] = ts['emotion_index'].rolling(window).mean().iloc[-1]
        
        return trends
    
    def _calculate_trend_direction(self, series: pd.Series) -> str:
        """
        Calculate trend direction using linear regression.
        
        Args:
            series: Time series data
            
        Returns:
            Trend direction: 'increasing', 'decreasing', or 'stable'
        """
        if len(series) < 2:
            return 'stable'
        
        # Simple linear regression slope
        x = np.arange(len(series))
        y = series.values
        
        # Remove NaN values
        mask = ~np.isnan(y)
        x = x[mask]
        y = y[mask]
        
        if len(x) < 2:
            return 'stable'
        
        slope = np.polyfit(x, y, 1)[0]
        
        if slope > 0.01:
            return 'increasing'
        elif slope < -0.01:
            return 'decreasing'
        else:
            return 'stable'


if __name__ == "__main__":
    # Example usage
    calculator = EmotionIndexCalculator()
    
    # Sample emotion scores
    emotions = {
        'joy': 0.8,
        'sadness': 0.1,
        'anger': 0.05,
        'fear': 0.02,
        'surprise': 0.03
    }
    
    index = calculator.calculate_single(emotions)
    print(f"Emotion Index: {index:.3f}")
    
    # Sample DataFrame
    sample_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=30),
        'emotion_joy': np.random.uniform(0.3, 0.9, 30),
        'emotion_sadness': np.random.uniform(0, 0.3, 30),
        'emotion_anger': np.random.uniform(0, 0.2, 30),
        'emotion_fear': np.random.uniform(0, 0.2, 30),
        'emotion_surprise': np.random.uniform(0, 0.3, 30)
    })
    
    # Calculate time series
    ts = calculator.calculate_time_series(sample_data, 'date', resample_freq='W')
    print("\nWeekly Emotion Index:\n", ts.head())
    
    # Get trends
    trends = calculator.get_emotion_trends(sample_data, 'date')
    print("\nEmotion Trends:", trends)

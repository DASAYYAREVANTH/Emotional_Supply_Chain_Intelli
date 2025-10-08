"""
Prophet-based forecaster with emotion index integration.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict
from prophet import Prophet
import matplotlib.pyplot as plt
import logging

# Suppress Prophet logging
logging.getLogger('prophet').setLevel(logging.WARNING)


class ProphetForecaster:
    """
    Time-series forecasting using Facebook Prophet with emotion regressors.
    
    Attributes:
        model: Prophet model instance
        fitted: Whether the model has been fitted
    """
    
    def __init__(
        self,
        growth: str = 'linear',
        seasonality_mode: str = 'multiplicative',
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = False,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0
    ):
        """
        Initialize Prophet forecaster.
        
        Args:
            growth: Growth type ('linear' or 'logistic')
            seasonality_mode: 'additive' or 'multiplicative'
            yearly_seasonality: Include yearly seasonality
            weekly_seasonality: Include weekly seasonality
            daily_seasonality: Include daily seasonality
            changepoint_prior_scale: Flexibility of trend
            seasonality_prior_scale: Strength of seasonality
        """
        self.growth = growth
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        
        self.model = None
        self.fitted = False
        self.regressors = []
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        date_column: str,
        target_column: str,
        regressor_columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Prepare data for Prophet (requires 'ds' and 'y' columns).
        
        Args:
            df: Input DataFrame
            date_column: Name of date column
            target_column: Name of target column (sales, demand, etc.)
            regressor_columns: List of additional regressor columns
            
        Returns:
            DataFrame formatted for Prophet
        """
        prophet_df = pd.DataFrame()
        prophet_df['ds'] = pd.to_datetime(df[date_column])
        prophet_df['y'] = df[target_column]
        
        if regressor_columns:
            for col in regressor_columns:
                if col in df.columns:
                    prophet_df[col] = df[col]
                    self.regressors.append(col)
        
        return prophet_df
    
    def fit(
        self,
        df: pd.DataFrame,
        date_column: str = 'ds',
        target_column: str = 'y',
        regressor_columns: Optional[List[str]] = None
    ):
        """
        Fit the Prophet model.
        
        Args:
            df: Training data
            date_column: Date column name
            target_column: Target variable name
            regressor_columns: Additional regressors (e.g., emotion_index)
        """
        # Prepare data if needed
        if date_column != 'ds' or target_column != 'y':
            prophet_df = self.prepare_data(
                df, date_column, target_column, regressor_columns
            )
        else:
            prophet_df = df.copy()
            if regressor_columns:
                self.regressors = regressor_columns
        
        # Initialize Prophet model
        self.model = Prophet(
            growth=self.growth,
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale
        )
        
        # Add regressors
        for regressor in self.regressors:
            self.model.add_regressor(regressor)
        
        # Fit model
        print("Fitting Prophet model...")
        self.model.fit(prophet_df)
        self.fitted = True
        print("Model fitted successfully!")
    
    def predict(
        self,
        periods: int,
        freq: str = 'D',
        future_regressors: Optional[pd.DataFrame] = None,
        include_history: bool = True
    ) -> pd.DataFrame:
        """
        Make future predictions.
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency of predictions (D, W, M, etc.)
            future_regressors: DataFrame with future regressor values
            include_history: Include historical data in output
            
        Returns:
            DataFrame with predictions
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(
            periods=periods,
            freq=freq,
            include_history=include_history
        )
        
        # Add future regressor values if provided
        if self.regressors and future_regressors is not None:
            for regressor in self.regressors:
                if regressor in future_regressors.columns:
                    # Merge on date
                    future = future.merge(
                        future_regressors[['ds', regressor]],
                        on='ds',
                        how='left'
                    )
                    # Forward fill for any missing values
                    future[regressor].fillna(method='ffill', inplace=True)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        return forecast
    
    def evaluate(
        self,
        test_df: pd.DataFrame,
        metrics: List[str] = ['mape', 'rmse', 'mae']
    ) -> Dict[str, float]:
        """
        Evaluate model performance on test data.
        
        Args:
            test_df: Test data with 'ds' and 'y' columns
            metrics: List of metrics to calculate
            
        Returns:
            Dictionary with metric values
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        # Make predictions on test dates
        forecast = self.model.predict(test_df[['ds'] + self.regressors])
        
        # Merge with actual values
        comparison = forecast[['ds', 'yhat']].merge(
            test_df[['ds', 'y']],
            on='ds'
        )
        
        results = {}
        
        y_true = comparison['y']
        y_pred = comparison['yhat']
        
        if 'mape' in metrics:
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            results['mape'] = mape
        
        if 'rmse' in metrics:
            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            results['rmse'] = rmse
        
        if 'mae' in metrics:
            mae = np.mean(np.abs(y_true - y_pred))
            results['mae'] = mae
        
        if 'r2' in metrics:
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            results['r2'] = r2
        
        return results
    
    def plot_forecast(
        self,
        forecast: pd.DataFrame,
        figsize: tuple = (12, 6)
    ):
        """
        Plot the forecast.
        
        Args:
            forecast: Forecast DataFrame from predict()
            figsize: Figure size
        """
        fig = self.model.plot(forecast, figsize=figsize)
        plt.title('Demand Forecast with Emotion Index')
        plt.xlabel('Date')
        plt.ylabel('Demand')
        plt.tight_layout()
        return fig
    
    def plot_components(
        self,
        forecast: pd.DataFrame,
        figsize: tuple = (12, 8)
    ):
        """
        Plot forecast components.
        
        Args:
            forecast: Forecast DataFrame from predict()
            figsize: Figure size
        """
        fig = self.model.plot_components(forecast, figsize=figsize)
        plt.tight_layout()
        return fig
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get regressor importance (coefficients).
        
        Returns:
            DataFrame with regressor names and their coefficients
        """
        if not self.fitted or not self.regressors:
            return pd.DataFrame()
        
        # Extract regressor coefficients from model
        params = self.model.params
        
        importance_data = []
        for regressor in self.regressors:
            if regressor in params:
                importance_data.append({
                    'regressor': regressor,
                    'coefficient': params[regressor].mean()
                })
        
        return pd.DataFrame(importance_data)


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    trend = np.linspace(100, 200, 365)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(365) / 365)
    emotion_effect = np.random.uniform(-0.5, 0.5, 365) * 30
    noise = np.random.normal(0, 5, 365)
    
    sales = trend + seasonality + emotion_effect + noise
    emotion_index = np.random.uniform(-0.3, 0.7, 365)
    
    df = pd.DataFrame({
        'date': dates,
        'sales': sales,
        'emotion_index': emotion_index
    })
    
    # Split data
    train_size = int(0.8 * len(df))
    train_df = df[:train_size]
    test_df = df[train_size:]
    
    # Initialize and fit forecaster
    forecaster = ProphetForecaster()
    forecaster.fit(
        train_df,
        date_column='date',
        target_column='sales',
        regressor_columns=['emotion_index']
    )
    
    # Make predictions
    future_regressors = pd.DataFrame({
        'ds': test_df['date'],
        'emotion_index': test_df['emotion_index']
    })
    
    forecast = forecaster.predict(
        periods=len(test_df),
        future_regressors=future_regressors
    )
    
    # Evaluate
    test_prophet = forecaster.prepare_data(
        test_df, 'date', 'sales', ['emotion_index']
    )
    metrics = forecaster.evaluate(test_prophet)
    print("Evaluation Metrics:", metrics)
    
    # Plot
    forecaster.plot_forecast(forecast)
    plt.show()

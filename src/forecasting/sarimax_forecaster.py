"""
SARIMAX-based forecaster with emotion index integration.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, List
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import warnings

warnings.filterwarnings('ignore')


class SARIMAXForecaster:
    """
    Time-series forecasting using SARIMAX with emotion regressors.
    
    SARIMAX: Seasonal AutoRegressive Integrated Moving Average with eXogenous regressors
    """
    
    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12),
        trend: str = 'c'
    ):
        """
        Initialize SARIMAX forecaster.
        
        Args:
            order: (p, d, q) - AR, differencing, MA orders
            seasonal_order: (P, D, Q, s) - seasonal orders and period
            trend: Trend component ('n', 'c', 't', 'ct')
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        
        self.model = None
        self.model_fit = None
        self.fitted = False
        self.exog_columns = []
    
    def check_stationarity(self, series: pd.Series) -> Dict[str, any]:
        """
        Check if time series is stationary using Augmented Dickey-Fuller test.
        
        Args:
            series: Time series data
            
        Returns:
            Dictionary with stationarity test results
        """
        result = adfuller(series.dropna())
        
        return {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
    
    def fit(
        self,
        y: pd.Series,
        exog: Optional[pd.DataFrame] = None,
        verbose: bool = True
    ):
        """
        Fit the SARIMAX model.
        
        Args:
            y: Target time series
            exog: Exogenous variables (e.g., emotion_index)
            verbose: Print fitting progress
        """
        if exog is not None:
            self.exog_columns = list(exog.columns)
        
        if verbose:
            print("Fitting SARIMAX model...")
            print(f"Order: {self.order}")
            print(f"Seasonal Order: {self.seasonal_order}")
            if exog is not None:
                print(f"Exogenous variables: {self.exog_columns}")
        
        # Initialize and fit model
        self.model = SARIMAX(
            y,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        self.model_fit = self.model.fit(disp=verbose)
        self.fitted = True
        
        if verbose:
            print("Model fitted successfully!")
            print(f"AIC: {self.model_fit.aic:.2f}")
            print(f"BIC: {self.model_fit.bic:.2f}")
    
    def predict(
        self,
        steps: int,
        exog: Optional[pd.DataFrame] = None,
        return_conf_int: bool = True,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Make future predictions.
        
        Args:
            steps: Number of steps to forecast
            exog: Future values of exogenous variables
            return_conf_int: Include confidence intervals
            alpha: Significance level for confidence intervals
            
        Returns:
            DataFrame with predictions and optionally confidence intervals
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Validate exogenous variables
        if self.exog_columns and exog is None:
            raise ValueError("Model was fitted with exogenous variables but none provided for prediction")
        
        # Make forecast
        forecast_result = self.model_fit.get_forecast(
            steps=steps,
            exog=exog
        )
        
        # Create result DataFrame
        forecast_df = pd.DataFrame({
            'yhat': forecast_result.predicted_mean
        })
        
        if return_conf_int:
            conf_int = forecast_result.conf_int(alpha=alpha)
            forecast_df['yhat_lower'] = conf_int.iloc[:, 0]
            forecast_df['yhat_upper'] = conf_int.iloc[:, 1]
        
        return forecast_df
    
    def evaluate(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        metrics: List[str] = ['mape', 'rmse', 'mae']
    ) -> Dict[str, float]:
        """
        Evaluate forecast accuracy.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            metrics: List of metrics to calculate
            
        Returns:
            Dictionary with metric values
        """
        results = {}
        
        # Align series
        y_true = y_true.values
        y_pred = y_pred.values
        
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
    
    def get_summary(self) -> str:
        """
        Get model summary.
        
        Returns:
            Model summary string
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        return str(self.model_fit.summary())
    
    def plot_diagnostics(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Plot diagnostic plots.
        
        Args:
            figsize: Figure size
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        import matplotlib.pyplot as plt
        
        fig = self.model_fit.plot_diagnostics(figsize=figsize)
        plt.tight_layout()
        return fig
    
    def forecast_with_validation(
        self,
        y: pd.Series,
        exog: Optional[pd.DataFrame] = None,
        train_size: float = 0.8,
        steps: int = 30
    ) -> Dict[str, any]:
        """
        Fit model and validate on held-out data.
        
        Args:
            y: Full time series
            exog: Full exogenous variables
            train_size: Proportion of data for training
            steps: Number of steps to forecast
            
        Returns:
            Dictionary with forecast and validation metrics
        """
        # Split data
        split_point = int(len(y) * train_size)
        
        y_train = y[:split_point]
        y_test = y[split_point:split_point + steps]
        
        if exog is not None:
            exog_train = exog[:split_point]
            exog_test = exog[split_point:split_point + steps]
        else:
            exog_train = None
            exog_test = None
        
        # Fit on training data
        self.fit(y_train, exog_train, verbose=False)
        
        # Forecast
        forecast_df = self.predict(steps=len(y_test), exog=exog_test)
        
        # Evaluate
        metrics = self.evaluate(y_test, forecast_df['yhat'])
        
        return {
            'forecast': forecast_df,
            'actual': y_test,
            'metrics': metrics
        }


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    
    # Generate synthetic sales data with trend, seasonality, and emotion effect
    trend = np.linspace(100, 200, 365)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(365) / 365)
    emotion_effect = np.random.uniform(-0.5, 0.5, 365) * 30
    noise = np.random.normal(0, 5, 365)
    
    sales = trend + seasonality + emotion_effect + noise
    emotion_index = np.random.uniform(-0.3, 0.7, 365)
    
    # Create Series
    y = pd.Series(sales, index=dates)
    exog = pd.DataFrame({'emotion_index': emotion_index}, index=dates)
    
    # Initialize forecaster
    forecaster = SARIMAXForecaster(
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7)  # Weekly seasonality
    )
    
    # Forecast with validation
    result = forecaster.forecast_with_validation(
        y, exog, train_size=0.8, steps=30
    )
    
    print("Validation Metrics:", result['metrics'])
    print("\nForecast (first 5 days):")
    print(result['forecast'].head())

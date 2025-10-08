# User Guide

## Table of Contents

1. [Quick Start](#quick-start)
2. [Data Preparation](#data-preparation)
3. [Emotion Analysis](#emotion-analysis)
4. [Demand Forecasting](#demand-forecasting)
5. [Dashboard Usage](#dashboard-usage)
6. [API Integration](#api-integration)

## Quick Start

### Running the Dashboard

The easiest way to get started is using the interactive dashboard:

```bash
streamlit run src/dashboard/app.py
```

This will open a web browser with the ESCI dashboard where you can:
- Upload your data
- Analyze emotions
- Generate forecasts
- View alerts and trends

### Using Sample Data

To test the system with sample data:

```python
import pandas as pd
from src.emotion_analysis import EmotionAnalyzer, EmotionIndexCalculator
from src.forecasting import ProphetForecaster

# Load sample data
df = pd.read_csv('data/sample/sample_reviews.csv')

# Analyze emotions
analyzer = EmotionAnalyzer()
df_with_emotions = analyzer.analyze_dataframe(df, 'review_text')

# Calculate emotion index
calculator = EmotionIndexCalculator()
df_with_index = calculator.calculate_dataframe(df_with_emotions)

print(df_with_index[['date', 'review_text', 'emotion_index']].head())
```

## Data Preparation

### Required Data Format

Your data should include:
- **Date column**: Timestamps for each observation
- **Text column**: Customer reviews, feedback, or comments
- **Sales/Demand column**: Numerical values to forecast

Example CSV format:
```csv
date,review_text,sales
2024-01-01,"Great product!",150
2024-01-02,"Very disappointed",80
2024-01-03,"Good value",120
```

### Preprocessing Data

```python
from src.data_processing.preprocess import DataProcessor

processor = DataProcessor()

# Load data
df = processor.load_csv('data/raw/your_data.csv', date_column='date')

# Clean text
df = processor.clean_text(df, 'review_text')

# Handle missing values
df = processor.handle_missing_values(df, strategy='drop')

# Save processed data
processor.save_processed_data(df, 'data/processed/clean_data.csv')
```

## Emotion Analysis

### Analyzing Single Text

```python
from src.emotion_analysis import EmotionAnalyzer

analyzer = EmotionAnalyzer()

text = "I love this product! It's amazing!"
emotions = analyzer.analyze_single(text)

print(emotions)
# Output: {'joy': 0.95, 'sadness': 0.01, 'anger': 0.01, ...}
```

### Batch Analysis

```python
reviews = [
    "Excellent service!",
    "Terrible experience",
    "It's okay"
]

results = analyzer.analyze_batch(reviews)
print(results)
```

### DataFrame Analysis

```python
# Analyze entire DataFrame
df_analyzed = analyzer.analyze_dataframe(df, text_column='review_text')

# View emotion columns
emotion_cols = [col for col in df_analyzed.columns if col.startswith('emotion_')]
print(df_analyzed[emotion_cols].head())
```

### Calculating Emotion Index

```python
from src.emotion_analysis import EmotionIndexCalculator

calculator = EmotionIndexCalculator()

# Add emotion index to DataFrame
df_with_index = calculator.calculate_dataframe(df_analyzed)

# View time series
emotion_ts = calculator.calculate_time_series(
    df_with_index,
    date_column='date',
    resample_freq='W'  # Weekly aggregation
)

print(emotion_ts)
```

## Demand Forecasting

### Using Prophet

```python
from src.forecasting import ProphetForecaster

# Initialize forecaster
forecaster = ProphetForecaster(
    seasonality_mode='multiplicative',
    yearly_seasonality=True
)

# Fit model
forecaster.fit(
    df_with_index,
    date_column='date',
    target_column='sales',
    regressor_columns=['emotion_index']
)

# Generate forecast
forecast = forecaster.predict(periods=30)

print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].head())
```

### Using SARIMAX

```python
from src.forecasting import SARIMAXForecaster
import pandas as pd

# Prepare data
y = df_with_index.set_index('date')['sales']
exog = df_with_index.set_index('date')[['emotion_index']]

# Initialize and fit
forecaster = SARIMAXForecaster(
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7)  # Weekly seasonality
)

forecaster.fit(y, exog=exog)

# Forecast
forecast = forecaster.predict(steps=30)
print(forecast)
```

### Model Evaluation

```python
# Split data
train_size = int(0.8 * len(df_with_index))
train_df = df_with_index[:train_size]
test_df = df_with_index[train_size:]

# Fit on training data
forecaster.fit(train_df, date_column='date', target_column='sales')

# Evaluate on test data
test_prophet = forecaster.prepare_data(test_df, 'date', 'sales')
metrics = forecaster.evaluate(test_prophet)

print(f"MAPE: {metrics['mape']:.2f}%")
print(f"RMSE: {metrics['rmse']:.2f}")
```

## Dashboard Usage

### Features

1. **Emotion Trends**: Visualize how customer emotions change over time
2. **Emotion Index**: Track the overall sentiment score
3. **Sales Forecast**: Predict future demand with confidence intervals
4. **Alerts**: Get notified when sentiment drops below thresholds
5. **KPIs**: Monitor key metrics at a glance

### Configuration

Edit `config/config.yaml` to customize:
- Alert thresholds
- Forecasting parameters
- Dashboard appearance
- Emotion weights

### Uploading Data

1. Launch the dashboard
2. Select "Upload File" in the sidebar
3. Choose your CSV file
4. The system will automatically process and analyze the data

## API Integration

### Tableau Integration

```python
# Export data for Tableau
df_export = df_with_index[['date', 'sales', 'emotion_index']]
df_export.to_csv('data/output/tableau_export.csv', index=False)
```

Then in Tableau:
1. Connect to the exported CSV
2. Create visualizations using the emotion_index as a dimension
3. Build dashboards combining sales and emotion metrics

### Power BI Integration

Similar to Tableau, export your data and connect Power BI to the CSV file or use DirectQuery for real-time updates.

## Best Practices

1. **Data Quality**: Ensure reviews are clean and representative
2. **Regular Updates**: Refresh data frequently for accurate trends
3. **Threshold Tuning**: Adjust alert thresholds based on your business needs
4. **Model Validation**: Regularly evaluate forecast accuracy
5. **Emotion Context**: Consider external factors affecting sentiment

## Troubleshooting

**Problem**: Emotion analysis is slow
**Solution**: Use GPU acceleration or reduce batch size

**Problem**: Forecast accuracy is low
**Solution**: Increase training data, tune hyperparameters, or try different models

**Problem**: Dashboard crashes
**Solution**: Check data format, reduce data size, or increase memory allocation

For more help, see [API Reference](api_reference.md) or open an issue on GitHub.

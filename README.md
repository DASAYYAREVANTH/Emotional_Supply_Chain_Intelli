<<<<<<< HEAD
# Emotional_Supply_Chain_Intelli
=======
# 🧠 Emotional Supply Chain Intelligence (ESCI)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()

## 📋 Overview

The **Emotional Supply Chain Intelligence (ESCI)** project is an innovative approach that integrates **customer emotions** with **demand forecasting** to help businesses make more informed and empathetic decisions. Traditional demand forecasting models rely heavily on historical sales data, often overlooking the emotional feedback customers share through reviews, complaints, or satisfaction scores. As a result, companies fail to understand *why* sales rise or fall — leading to issues like stockouts, excess inventory, or missed market opportunities.

ESCI bridges this gap by combining **Natural Language Processing (NLP)** and **time-series forecasting**. It uses advanced language models (like BERT) to analyze customer reviews, extract dominant emotions, and compute an **Emotion Index** — a numerical score that represents the collective mood of consumers over time. This emotion index is then integrated into predictive models such as **Prophet** or **SARIMAX**, enhancing the accuracy of sales forecasts by capturing shifts in customer sentiment.

## 🔍 Key Highlights

* **Emotion Detection:** Extracts customer emotions using BERT-based NLP
* **Emotion Index:** Quantifies emotional sentiment to track mood trends
* **Forecasting Models:** Uses Prophet/SARIMAX with emotion as a regressor
* **Interactive Dashboard:** Real-time insights, KPIs, and alerts
* **Business Intelligence Integration:** Seamlessly connects with Tableau/Power BI

## 💡 Real-World Impact

This project can be adopted by industries such as **retail, FMCG, e-commerce, and healthcare**, where customer sentiment directly impacts sales and service performance. By aligning operational planning with emotional analytics, businesses can:

* ✅ Anticipate demand shifts before they happen
* ✅ Enhance customer satisfaction through proactive response
* ✅ Reduce losses from overstocking or undersupply
* ✅ Strengthen brand loyalty with data-driven empathy

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Input Layer                         │
│  (Customer Reviews, Sales Data, Satisfaction Scores)        │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│              NLP Processing Layer                            │
│  • BERT-based Emotion Detection                             │
│  • Sentiment Analysis                                        │
│  • Emotion Index Calculation                                │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│           Time-Series Forecasting Layer                      │
│  • Prophet Model                                             │
│  • SARIMAX Model                                             │
│  • Emotion-Enhanced Predictions                             │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│          Visualization & Alert Layer                         │
│  • Interactive Dashboard (Streamlit/Dash)                   │
│  • Real-time KPIs                                            │
│  • Threshold-based Alerts                                    │
│  • BI Integration (Tableau/Power BI)                        │
└─────────────────────────────────────────────────────────────┘
```

## 📂 Project Structure

```
emo/
├── data/                      # Data directory
│   ├── raw/                   # Raw data files
│   ├── processed/             # Processed data
│   └── sample/                # Sample datasets
├── src/                       # Source code
│   ├── data_processing/       # Data preprocessing modules
│   ├── emotion_analysis/      # NLP and emotion detection
│   ├── forecasting/           # Time-series models
│   ├── dashboard/             # Dashboard application
│   └── utils/                 # Utility functions
├── models/                    # Saved models
├── notebooks/                 # Jupyter notebooks
├── tests/                     # Unit tests
├── config/                    # Configuration files
├── docs/                      # Documentation
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd emo
```

2. **Create a virtual environment**
```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download required models**
```bash
python src/utils/download_models.py
```

### Quick Start

1. **Process your data**
```bash
python src/data_processing/preprocess.py --input data/raw/reviews.csv
```

2. **Run emotion analysis**
```bash
python src/emotion_analysis/analyze_emotions.py --data data/processed/reviews_clean.csv
```

3. **Generate forecasts**
```bash
python src/forecasting/forecast.py --model prophet --with-emotions
```

4. **Launch the dashboard**
```bash
streamlit run src/dashboard/app.py
```

## 📊 Features

### 1. Emotion Detection
- Multi-class emotion classification (joy, anger, sadness, fear, surprise, disgust)
- BERT-based transformer models
- Confidence scoring for each emotion
- Batch processing for large datasets

### 2. Emotion Index
- Weighted emotion scoring
- Time-series aggregation
- Trend detection
- Outlier identification

### 3. Demand Forecasting
- Prophet model with custom regressors
- SARIMAX with emotion features
- Model comparison and evaluation
- Confidence intervals

### 4. Interactive Dashboard
- Real-time emotion trends
- Sales forecast visualization
- KPI monitoring
- Alert management
- Export capabilities

### 5. BI Integration
- Tableau connector
- Power BI data export
- Custom API endpoints
- Scheduled data updates

## 📈 Usage Examples

### Example 1: Analyze Customer Reviews
```python
from src.emotion_analysis import EmotionAnalyzer

analyzer = EmotionAnalyzer(model_name='bert-base-uncased')
reviews = ["This product is amazing!", "Very disappointed with quality"]
emotions = analyzer.analyze(reviews)
print(emotions)
```

### Example 2: Create Emotion Index
```python
from src.emotion_analysis import EmotionIndexCalculator

calculator = EmotionIndexCalculator()
emotion_index = calculator.calculate(emotions_df, date_column='date')
```

### Example 3: Forecast with Emotions
```python
from src.forecasting import ProphetForecaster

forecaster = ProphetForecaster()
forecaster.fit(sales_data, regressors=['emotion_index'])
forecast = forecaster.predict(periods=30)
```

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=src tests/
```

## 📚 Documentation

Detailed documentation is available in the `docs/` directory:
- [Installation Guide](docs/installation.md)
- [User Guide](docs/user_guide.md)
- [API Reference](docs/api_reference.md)
- [Contributing Guide](docs/contributing.md)

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guide](docs/contributing.md) for details on our code of conduct and the process for submitting pull requests.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- Your Name - *Initial work*

## 🙏 Acknowledgments

- Hugging Face for transformer models
- Facebook Prophet team
- Streamlit community
- Open-source contributors

## 📞 Contact

For questions or support, please reach out:
- Email: your.email@example.com
- Issues: [GitHub Issues](your-repo-url/issues)

---

**⭐ If you find this project helpful, please consider giving it a star!**
>>>>>>> a843569 (emotional project)

# Installation Guide

## Prerequisites

Before installing ESCI, ensure you have:

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment tool (venv or conda)
- Git (for cloning the repository)

## Installation Steps

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd emo
```

### 2. Create Virtual Environment

#### Using venv (Windows)
```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### Using venv (Linux/Mac)
```bash
python3 -m venv venv
source venv/bin/activate
```

#### Using conda
```bash
conda create -n esci python=3.9
conda activate esci
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages including:
- Transformers and PyTorch for NLP
- Prophet and Statsmodels for forecasting
- Streamlit for the dashboard
- And many more dependencies

### 4. Download Pre-trained Models

Some models need to be downloaded on first use:

```python
python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; AutoTokenizer.from_pretrained('bhadresh-savani/distilbert-base-uncased-emotion'); AutoModelForSequenceClassification.from_pretrained('bhadresh-savani/distilbert-base-uncased-emotion')"
```

### 5. Verify Installation

Run the test suite to verify everything is installed correctly:

```bash
pytest tests/
```

## GPU Support (Optional)

For faster emotion analysis, you can install PyTorch with CUDA support:

### CUDA 11.8
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### CUDA 12.1
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Troubleshooting

### Common Issues

**Issue**: `ImportError: No module named 'prophet'`
**Solution**: 
```bash
pip install prophet
# On Windows, you might need: pip install pystan==2.19.1.1 prophet
```

**Issue**: PyTorch installation fails
**Solution**: Install PyTorch from the official website: https://pytorch.org/get-started/locally/

**Issue**: Streamlit doesn't start
**Solution**:
```bash
pip install --upgrade streamlit
```

## Next Steps

After installation, refer to the [User Guide](user_guide.md) for usage instructions.

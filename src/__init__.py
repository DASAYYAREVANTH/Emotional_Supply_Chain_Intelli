"""
Emotional Supply Chain Intelligence (ESCI)
A system for integrating customer emotions with demand forecasting.
"""

__version__ = "1.0.0"
__author__ = "ESCI Team"
__license__ = "MIT"

from .emotion_analysis import EmotionAnalyzer, EmotionIndexCalculator
from .forecasting import ProphetForecaster, SARIMAXForecaster

__all__ = [
    "EmotionAnalyzer",
    "EmotionIndexCalculator",
    "ProphetForecaster",
    "SARIMAXForecaster",
]

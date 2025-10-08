"""
Emotion Analyzer using BERT-based transformer models.
"""

import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Union
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline
)
from tqdm import tqdm


class EmotionAnalyzer:
    """
    Analyzes text data to extract emotions using transformer models.
    
    Attributes:
        model_name (str): Name of the pre-trained model
        device (str): Device to run inference on (cuda/cpu)
        batch_size (int): Batch size for processing
    """
    
    EMOTION_LABELS = {
        0: "sadness",
        1: "joy",
        2: "love",
        3: "anger",
        4: "fear",
        5: "surprise"
    }
    
    def __init__(
        self,
        model_name: str = "bhadresh-savani/distilbert-base-uncased-emotion",
        device: str = None,
        batch_size: int = 32
    ):
        """
        Initialize the emotion analyzer.
        
        Args:
            model_name: Hugging Face model identifier
            device: Device to use (cuda/cpu/mps)
            batch_size: Batch size for processing
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        print(f"Loading model: {self.model_name} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        ).to(self.device)
        
        # Create pipeline for easier inference
        self.classifier = pipeline(
            "text-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.device == "cuda" else -1,
            return_all_scores=True
        )
    
    def analyze_single(self, text: str) -> Dict[str, float]:
        """
        Analyze emotion in a single text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with emotion scores
        """
        if not text or not isinstance(text, str):
            return self._empty_emotion_dict()
        
        results = self.classifier(text[:512])[0]  # Truncate to max length
        
        emotion_scores = {}
        for result in results:
            emotion_scores[result['label']] = result['score']
        
        # Add dominant emotion
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        emotion_scores['dominant_emotion'] = dominant_emotion
        
        return emotion_scores
    
    def analyze_batch(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Analyze emotions in a batch of texts.
        
        Args:
            texts: List of texts to analyze
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with emotion scores for each text
        """
        results = []
        
        # Process in batches
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Analyzing emotions")
        
        for i in iterator:
            batch = texts[i:i + self.batch_size]
            
            # Filter out invalid texts
            valid_batch = [
                t[:512] if isinstance(t, str) and t else ""
                for t in batch
            ]
            
            batch_results = self.classifier(valid_batch)
            
            for text_results in batch_results:
                emotion_scores = {}
                for result in text_results:
                    emotion_scores[result['label']] = result['score']
                
                # Add dominant emotion
                dominant_emotion = max(emotion_scores, key=emotion_scores.get)
                emotion_scores['dominant_emotion'] = dominant_emotion
                
                results.append(emotion_scores)
        
        return pd.DataFrame(results)
    
    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str,
        prefix: str = "emotion_"
    ) -> pd.DataFrame:
        """
        Analyze emotions in a DataFrame column.
        
        Args:
            df: Input DataFrame
            text_column: Name of column containing text
            prefix: Prefix for new emotion columns
            
        Returns:
            DataFrame with added emotion columns
        """
        df_copy = df.copy()
        
        # Get emotion scores
        emotion_df = self.analyze_batch(df[text_column].tolist())
        
        # Add prefix to columns
        emotion_df.columns = [
            f"{prefix}{col}" if col != 'dominant_emotion'
            else f"{prefix}dominant"
            for col in emotion_df.columns
        ]
        
        # Concatenate with original dataframe
        result = pd.concat([df_copy, emotion_df], axis=1)
        
        return result
    
    def _empty_emotion_dict(self) -> Dict[str, float]:
        """Return empty emotion dictionary."""
        return {
            emotion: 0.0
            for emotion in ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
        } | {'dominant_emotion': 'neutral'}
    
    def get_emotion_statistics(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Calculate emotion statistics from analyzed DataFrame.
        
        Args:
            df: DataFrame with emotion columns
            
        Returns:
            Dictionary with emotion statistics
        """
        emotion_cols = [col for col in df.columns if col.startswith('emotion_')]
        
        stats = {
            'mean_scores': df[emotion_cols].mean().to_dict(),
            'std_scores': df[emotion_cols].std().to_dict(),
            'dominant_distribution': df['emotion_dominant'].value_counts().to_dict()
            if 'emotion_dominant' in df.columns else {}
        }
        
        return stats


if __name__ == "__main__":
    # Example usage
    analyzer = EmotionAnalyzer()
    
    sample_texts = [
        "I absolutely love this product! It's amazing!",
        "This is the worst experience ever. Very disappointed.",
        "The service was okay, nothing special.",
    ]
    
    # Analyze single text
    result = analyzer.analyze_single(sample_texts[0])
    print("Single text analysis:", result)
    
    # Analyze batch
    batch_results = analyzer.analyze_batch(sample_texts)
    print("\nBatch analysis:\n", batch_results)

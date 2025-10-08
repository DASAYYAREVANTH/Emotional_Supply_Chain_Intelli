"""
Interactive Dashboard for ESCI
Built with Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.emotion_analysis import EmotionAnalyzer, EmotionIndexCalculator
from src.forecasting import ProphetForecaster


# Page configuration
st.set_page_config(
    page_title="Emotional Supply Chain Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .alert-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-danger {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .alert-warning {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    .alert-success {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
    }
    </style>
""", unsafe_allow_html=True)


def load_sample_data():
    """Load or generate sample data."""
    np.random.seed(42)
    
    # Generate 90 days of data
    dates = pd.date_range(end=datetime.now(), periods=90, freq='D')
    
    # Synthetic sales data
    trend = np.linspace(100, 150, 90)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(90) / 7)
    noise = np.random.normal(0, 5, 90)
    sales = trend + seasonality + noise
    
    # Synthetic emotion data
    emotion_joy = np.random.uniform(0.2, 0.8, 90)
    emotion_anger = np.random.uniform(0, 0.3, 90)
    emotion_sadness = np.random.uniform(0, 0.3, 90)
    
    df = pd.DataFrame({
        'date': dates,
        'sales': sales,
        'emotion_joy': emotion_joy,
        'emotion_anger': emotion_anger,
        'emotion_sadness': emotion_sadness,
        'emotion_fear': np.random.uniform(0, 0.2, 90),
        'emotion_surprise': np.random.uniform(0, 0.3, 90),
    })
    
    # Calculate emotion index
    calculator = EmotionIndexCalculator()
    df = calculator.calculate_dataframe(df)
    
    return df


def plot_emotion_trends(df):
    """Plot emotion trends over time."""
    fig = go.Figure()
    
    emotions = ['joy', 'anger', 'sadness', 'fear', 'surprise']
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12']
    
    for emotion, color in zip(emotions, colors):
        col = f'emotion_{emotion}'
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df['date'],
                y=df[col],
                name=emotion.capitalize(),
                mode='lines',
                line=dict(color=color, width=2)
            ))
    
    fig.update_layout(
        title="Customer Emotion Trends",
        xaxis_title="Date",
        yaxis_title="Emotion Score",
        hovermode='x unified',
        height=400
    )
    
    return fig


def plot_emotion_index(df):
    """Plot emotion index over time."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['emotion_index'],
        name='Emotion Index',
        fill='tozeroy',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Add threshold lines
    fig.add_hline(y=-0.5, line_dash="dash", line_color="orange", 
                  annotation_text="Warning Threshold")
    fig.add_hline(y=-0.7, line_dash="dash", line_color="red", 
                  annotation_text="Critical Threshold")
    
    fig.update_layout(
        title="Emotion Index Over Time",
        xaxis_title="Date",
        yaxis_title="Emotion Index",
        yaxis_range=[-1, 1],
        hovermode='x unified',
        height=400
    )
    
    return fig


def plot_sales_forecast(df, forecast_df):
    """Plot sales with forecast."""
    fig = go.Figure()
    
    # Historical sales
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['sales'],
        name='Historical Sales',
        mode='lines',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat'],
        name='Forecast',
        mode='lines',
        line=dict(color='#ff7f0e', width=2, dash='dash')
    ))
    
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat_upper'],
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'],
        y=forecast_df['yhat_lower'],
        mode='lines',
        line=dict(width=0),
        fillcolor='rgba(255, 127, 14, 0.2)',
        fill='tonexty',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title="Sales Forecast",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode='x unified',
        height=400
    )
    
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 Emotional Supply Chain Intelligence</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    
    # Data source selection
    data_source = st.sidebar.radio(
        "Data Source",
        ["Sample Data", "Upload File"]
    )
    
    if data_source == "Upload File":
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=['csv']
        )
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
        else:
            st.info("Please upload a CSV file or select Sample Data")
            return
    else:
        df = load_sample_data()
    
    # Forecast settings
    st.sidebar.subheader("📊 Forecast Settings")
    forecast_days = st.sidebar.slider("Forecast Days", 7, 90, 30)
    
    # Alert thresholds
    st.sidebar.subheader("⚠️ Alert Thresholds")
    warning_threshold = st.sidebar.slider("Warning Threshold", -1.0, 0.0, -0.5, 0.1)
    critical_threshold = st.sidebar.slider("Critical Threshold", -1.0, 0.0, -0.7, 0.1)
    
    # Main content
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_emotion = df['emotion_index'].iloc[-1]
        delta = df['emotion_index'].iloc[-1] - df['emotion_index'].iloc[-7]
        st.metric(
            "Current Emotion Index",
            f"{current_emotion:.3f}",
            f"{delta:+.3f} (7d)"
        )
    
    with col2:
        avg_sales = df['sales'].mean()
        st.metric(
            "Average Sales",
            f"{avg_sales:.0f}",
            f"{df['sales'].iloc[-1] - avg_sales:+.0f}"
        )
    
    with col3:
        positive_ratio = (df['emotion_index'] > 0).mean() * 100
        st.metric(
            "Positive Days",
            f"{positive_ratio:.1f}%"
        )
    
    with col4:
        trend = "📈 Improving" if delta > 0 else "📉 Declining"
        st.metric("Trend", trend)
    
    # Alerts
    st.subheader("🚨 Alerts")
    
    recent_emotion = df['emotion_index'].iloc[-7:].mean()
    
    if recent_emotion < critical_threshold:
        st.markdown(
            '<div class="alert-box alert-danger"><strong>🔴 Critical Alert:</strong> '
            'Emotion index is critically low. Immediate action required!</div>',
            unsafe_allow_html=True
        )
    elif recent_emotion < warning_threshold:
        st.markdown(
            '<div class="alert-box alert-warning"><strong>🟡 Warning:</strong> '
            'Emotion index is below threshold. Monitor closely.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="alert-box alert-success"><strong>🟢 Status:</strong> '
            'Emotion levels are healthy.</div>',
            unsafe_allow_html=True
        )
    
    # Visualizations
    st.subheader("📈 Emotion Analytics")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "Emotion Trends", "Emotion Index", "Sales Forecast", "Data Table"
    ])
    
    with tab1:
        fig = plot_emotion_trends(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = plot_emotion_index(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        with st.spinner("Generating forecast..."):
            # Prepare data for Prophet
            forecaster = ProphetForecaster()
            prophet_df = forecaster.prepare_data(
                df, 'date', 'sales', ['emotion_index']
            )
            
            # Fit model
            forecaster.fit(prophet_df[['ds', 'y', 'emotion_index']])
            
            # Generate future emotion values (simplified)
            future_dates = pd.date_range(
                start=df['date'].max() + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )
            future_emotion = pd.DataFrame({
                'ds': future_dates,
                'emotion_index': [df['emotion_index'].mean()] * forecast_days
            })
            
            # Forecast
            forecast = forecaster.predict(
                periods=forecast_days,
                future_regressors=future_emotion,
                include_history=False
            )
            
            fig = plot_sales_forecast(df, forecast)
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast summary
            st.subheader("Forecast Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg Forecast", f"{forecast['yhat'].mean():.0f}")
            with col2:
                st.metric("Min Forecast", f"{forecast['yhat'].min():.0f}")
            with col3:
                st.metric("Max Forecast", f"{forecast['yhat'].max():.0f}")
    
    with tab4:
        st.dataframe(
            df.tail(20).sort_values('date', ascending=False),
            use_container_width=True
        )
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Emotional Supply Chain Intelligence Dashboard | Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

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


def plot_dominant_emotion_distribution(df):
    """Plot distribution of dominant emotions."""
    # Calculate dominant emotion for each row
    emotion_cols = ['emotion_joy', 'emotion_anger', 'emotion_sadness', 
                    'emotion_fear', 'emotion_surprise']
    
    # Find dominant emotion
    dominant_emotions = []
    for _, row in df.iterrows():
        emotions = {col.replace('emotion_', ''): row[col] for col in emotion_cols if col in df.columns}
        if emotions:
            dominant = max(emotions, key=emotions.get)
            dominant_emotions.append(dominant)
        else:
            dominant_emotions.append('neutral')
    
    # Count occurrences
    emotion_counts = pd.Series(dominant_emotions).value_counts()
    
    # Define colors for emotions
    emotion_colors = {
        'joy': '#2ecc71',
        'anger': '#e74c3c',
        'sadness': '#3498db',
        'fear': '#9b59b6',
        'surprise': '#f39c12',
        'neutral': '#95a5a6'
    }
    
    colors = [emotion_colors.get(emotion, '#95a5a6') for emotion in emotion_counts.index]
    
    # Create pie chart
    fig = go.Figure(data=[go.Pie(
        labels=emotion_counts.index.str.capitalize(),
        values=emotion_counts.values,
        marker=dict(colors=colors),
        hole=0.4,
        textposition='auto',
        textinfo='label+percent'
    )])
    
    fig.update_layout(
        title="Dominant Emotion Distribution",
        height=400,
        showlegend=True
    )
    
    return fig


def plot_dominant_emotion_timeline(df):
    """Plot dominant emotion changes over time."""
    emotion_cols = ['emotion_joy', 'emotion_anger', 'emotion_sadness', 
                    'emotion_fear', 'emotion_surprise']
    
    # Find dominant emotion for each date
    dominant_emotions = []
    for _, row in df.iterrows():
        emotions = {col.replace('emotion_', ''): row[col] for col in emotion_cols if col in df.columns}
        if emotions:
            dominant = max(emotions, key=emotions.get)
            dominant_emotions.append(dominant)
        else:
            dominant_emotions.append('neutral')
    
    df_plot = df.copy()
    df_plot['dominant_emotion'] = dominant_emotions
    
    # Create color mapping
    emotion_colors = {
        'joy': '#2ecc71',
        'anger': '#e74c3c',
        'sadness': '#3498db',
        'fear': '#9b59b6',
        'surprise': '#f39c12',
        'neutral': '#95a5a6'
    }
    
    # Create numeric encoding for plotting
    emotion_to_num = {emotion: i for i, emotion in enumerate(emotion_colors.keys())}
    df_plot['emotion_num'] = df_plot['dominant_emotion'].map(emotion_to_num)
    df_plot['color'] = df_plot['dominant_emotion'].map(emotion_colors)
    
    fig = go.Figure()
    
    # Add scatter plot with colors
    for emotion in emotion_colors.keys():
        mask = df_plot['dominant_emotion'] == emotion
        if mask.any():
            fig.add_trace(go.Scatter(
                x=df_plot[mask]['date'],
                y=df_plot[mask]['emotion_num'],
                mode='markers',
                name=emotion.capitalize(),
                marker=dict(
                    color=emotion_colors[emotion],
                    size=12,
                    line=dict(color='white', width=1)
                ),
                hovertemplate=f'<b>{emotion.capitalize()}</b><br>Date: %{{x}}<extra></extra>'
            ))
    
    fig.update_layout(
        title="Dominant Emotion Timeline",
        xaxis_title="Date",
        yaxis_title="Emotion",
        yaxis=dict(
            tickmode='array',
            tickvals=list(emotion_to_num.values()),
            ticktext=[e.capitalize() for e in emotion_to_num.keys()]
        ),
        hovermode='closest',
        height=400,
        showlegend=True
    )
    
    return fig


def plot_emotion_correlation_heatmap(df):
    """Plot correlation between emotions and sales."""
    emotion_cols = ['emotion_joy', 'emotion_anger', 'emotion_sadness', 
                    'emotion_fear', 'emotion_surprise']
    
    # Select relevant columns
    cols_to_correlate = emotion_cols + ['sales', 'emotion_index']
    cols_to_correlate = [col for col in cols_to_correlate if col in df.columns]
    
    # Calculate correlation
    corr_matrix = df[cols_to_correlate].corr()
    
    # Clean column names
    clean_names = [col.replace('emotion_', '').capitalize() for col in corr_matrix.columns]
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=clean_names,
        y=clean_names,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Emotion-Sales Correlation Matrix",
        height=500,
        xaxis={'side': 'bottom'}
    )
    
    return fig


def create_emotion_gauge(emotion_score, emotion_name):
    """Create a gauge chart for emotion intensity."""
    emotion_colors = {
        'joy': '#2ecc71',
        'anger': '#e74c3c',
        'sadness': '#3498db',
        'fear': '#9b59b6',
        'surprise': '#f39c12'
    }
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=emotion_score * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': emotion_name.capitalize(), 'font': {'size': 16}},
        number={'suffix': "%", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': emotion_colors.get(emotion_name, '#95a5a6')},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 33], 'color': '#f8f9fa'},
                {'range': [33, 66], 'color': '#e9ecef'},
                {'range': [66, 100], 'color': '#dee2e6'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
    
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
    
    # Calculate dominant emotion
    emotion_cols = ['emotion_joy', 'emotion_anger', 'emotion_sadness', 
                    'emotion_fear', 'emotion_surprise']
    
    # Get current dominant emotion
    current_emotions = {col.replace('emotion_', ''): df[col].iloc[-1] 
                       for col in emotion_cols if col in df.columns}
    current_dominant = max(current_emotions, key=current_emotions.get) if current_emotions else 'neutral'
    
    # Get overall dominant emotion
    avg_emotions = {col.replace('emotion_', ''): df[col].mean() 
                   for col in emotion_cols if col in df.columns}
    overall_dominant = max(avg_emotions, key=avg_emotions.get) if avg_emotions else 'neutral'
    
    # Emotion emojis
    emotion_emojis = {
        'joy': '😊',
        'anger': '😠',
        'sadness': '😢',
        'fear': '😰',
        'surprise': '😲',
        'neutral': '😐'
    }
    
    # Main content
    col1, col2, col3, col4, col5 = st.columns(5)
    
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
        emoji = emotion_emojis.get(current_dominant, '😐')
        st.metric(
            "Current Dominant",
            f"{emoji} {current_dominant.capitalize()}"
        )
    
    with col5:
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
    
    # Dominant Emotion Section
    st.subheader("🎭 Dominant Emotion Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_dist = plot_dominant_emotion_distribution(df)
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col2:
        fig_timeline = plot_dominant_emotion_timeline(df)
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    # Emotion Intensity Gauges
    st.subheader("🎯 Current Emotion Intensity")
    
    gauge_cols = st.columns(5)
    emotions_to_show = ['joy', 'anger', 'sadness', 'fear', 'surprise']
    
    for idx, emotion in enumerate(emotions_to_show):
        with gauge_cols[idx]:
            col_name = f'emotion_{emotion}'
            if col_name in df.columns:
                current_value = df[col_name].iloc[-1]
                fig_gauge = create_emotion_gauge(current_value, emotion)
                st.plotly_chart(fig_gauge, use_container_width=True)
    
    # Visualizations
    st.subheader("📈 Emotion Analytics")
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Emotion Trends", "Emotion Index", "Correlation Analysis", 
        "Sales Forecast", "Emotion Summary", "Data Table"
    ])
    
    with tab1:
        fig = plot_emotion_trends(df)
        st.plotly_chart(fig, use_container_width=True)
        
        # Add insights
        st.markdown("### 📊 Insights")
        for emotion in emotions_to_show:
            col_name = f'emotion_{emotion}'
            if col_name in df.columns:
                avg_val = df[col_name].mean()
                trend_val = df[col_name].iloc[-1] - df[col_name].iloc[-7]
                trend_icon = "📈" if trend_val > 0 else "📉"
                st.write(f"{trend_icon} **{emotion.capitalize()}**: Avg {avg_val:.2%}, 7-day change {trend_val:+.2%}")
    
    with tab2:
        fig = plot_emotion_index(df)
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics
        st.markdown("### 📊 Emotion Index Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Index", f"{df['emotion_index'].mean():.3f}")
        with col2:
            st.metric("Std Deviation", f"{df['emotion_index'].std():.3f}")
        with col3:
            st.metric("Range", f"{df['emotion_index'].max() - df['emotion_index'].min():.3f}")
    
    with tab3:
        fig_corr = plot_emotion_correlation_heatmap(df)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        st.markdown("### 💡 Key Findings")
        st.write("""
        - **Positive correlation**: Emotions that increase sales
        - **Negative correlation**: Emotions that decrease sales
        - **Strong correlations** (>0.5 or <-0.5) indicate significant relationships
        """)
    
    with tab4:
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
    
    with tab5:
        st.markdown("### 📋 Emotion Summary Report")
        
        # Overall statistics
        st.markdown("#### Overall Emotion Distribution")
        emotion_stats = pd.DataFrame({
            'Emotion': emotions_to_show,
            'Average Score': [df[f'emotion_{e}'].mean() for e in emotions_to_show if f'emotion_{e}' in df.columns],
            'Max Score': [df[f'emotion_{e}'].max() for e in emotions_to_show if f'emotion_{e}' in df.columns],
            'Min Score': [df[f'emotion_{e}'].min() for e in emotions_to_show if f'emotion_{e}' in df.columns],
        })
        st.dataframe(emotion_stats.style.format({
            'Average Score': '{:.2%}',
            'Max Score': '{:.2%}',
            'Min Score': '{:.2%}'
        }), use_container_width=True)
        
        # Dominant emotion breakdown
        st.markdown("#### Dominant Emotion Frequency")
        emotion_cols_temp = ['emotion_joy', 'emotion_anger', 'emotion_sadness', 
                            'emotion_fear', 'emotion_surprise']
        dominant_list = []
        for _, row in df.iterrows():
            emotions_dict = {col.replace('emotion_', ''): row[col] 
                           for col in emotion_cols_temp if col in df.columns}
            if emotions_dict:
                dominant_list.append(max(emotions_dict, key=emotions_dict.get))
        
        dominant_counts = pd.Series(dominant_list).value_counts()
        dominant_df = pd.DataFrame({
            'Emotion': dominant_counts.index.str.capitalize(),
            'Count': dominant_counts.values,
            'Percentage': (dominant_counts.values / len(df) * 100).round(2)
        })
        st.dataframe(dominant_df, use_container_width=True)
        
        # Recommendations
        st.markdown("#### 🎯 Recommendations")
        if overall_dominant == 'joy':
            st.success("✅ Customer sentiment is predominantly positive. Maintain current strategies!")
        elif overall_dominant == 'anger':
            st.error("⚠️ High anger detected. Investigate customer complaints and quality issues.")
        elif overall_dominant == 'sadness':
            st.warning("😔 Customers show sadness. Consider improving customer support and product quality.")
        elif overall_dominant == 'fear':
            st.warning("😰 Fear detected. Address security, safety, or reliability concerns.")
        elif overall_dominant == 'surprise':
            st.info("😲 High surprise levels. Could indicate unexpected experiences - verify if positive or negative.")
    
    with tab6:
        st.dataframe(
            df.tail(20).sort_values('date', ascending=False),
            use_container_width=True
        )
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Data as CSV",
            data=csv,
            file_name=f"esci_data_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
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

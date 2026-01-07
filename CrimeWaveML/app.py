import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from streamlit_folium import st_folium

from data_generator import CrimeDataGenerator
from ml_model import CrimePredictionModel
from visualizations import CrimeVisualizer
from route_optimizer import PatrolRouteOptimizer

st.set_page_config(
    page_title="CrimeWaveML - Urban Crime Predictor",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 5px;
    }
    h1, h2, h3 {
        color: #ff6b6b;
    }
    .css-1d391kg {
        padding-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_data_and_model():
    generator = CrimeDataGenerator()
    
    with st.spinner("Generating historical crime data..."):
        historical_data = generator.generate_historical_data(n_records=5000, days_back=365)
    
    model = CrimePredictionModel()
    
    with st.spinner("Training ML model..."):
        training_results = model.train(historical_data)
    
    return generator, historical_data, model, training_results

@st.cache_data
def generate_predictions(_generator, _model, hours=48):
    future_data = _generator.generate_future_predictions(hours_ahead=hours)
    
    future_data['weather'] = np.random.choice(
        ['Clear', 'Rain', 'Cloudy', 'Fog'],
        size=len(future_data),
        p=[0.5, 0.2, 0.2, 0.1]
    )
    future_data['temperature'] = 60 + np.random.normal(0, 10, len(future_data))
    future_data['is_weekend'] = future_data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    future_data['is_night'] = future_data['hour'].apply(lambda x: 1 if (x >= 22 or x <= 4) else 0)
    future_data['month'] = future_data['timestamp'].dt.month
    
    predictions = _model.predict_risk(future_data)
    
    return predictions

def main():
    st.title("🚔 CrimeWaveML - Urban Crime Pattern Predictor")
    st.markdown("### AI-Powered Predictive Policing Platform")

    if 'initialized' not in st.session_state:
        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button("Initialize App", type="primary"):
                generator, historical_data, model, training_results = load_data_and_model()
                st.session_state['generator'] = generator
                st.session_state['historical_data'] = historical_data
                st.session_state['model'] = model
                st.session_state['training_results'] = training_results
                st.session_state['initialized'] = True
                st.rerun()
        st.info("Click 'Initialize App' to generate data and train the model.")
        return

    generator = st.session_state['generator']
    historical_data = st.session_state['historical_data']
    model = st.session_state['model']
    training_results = st.session_state['training_results']
    visualizer = CrimeVisualizer()
    
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3093/3093178.png", width=100)
        st.markdown("## 🎯 Navigation")
        
        page = st.radio(
            "Select View",
            ["📊 Dashboard", "🔮 Predictions", "📈 Analytics", "🗺️ Patrol Routes"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        
        prediction_hours = st.slider(
            "Prediction Window (hours)",
            min_value=6,
            max_value=72,
            value=48,
            step=6
        )
        
        st.markdown("---")
        st.markdown("### 📊 Model Stats")
        st.metric("Model Accuracy", f"{training_results['accuracy']:.1%}")
        st.metric("Training Samples", f"{training_results['train_samples']:,}")
        st.metric("Historical Records", f"{len(historical_data):,}")
        
        st.markdown("---")
        st.markdown("### 🔄 Live Updates")
        if st.button("🔄 Refresh Predictions"):
            st.cache_data.clear()
            st.rerun()
        
        last_update = datetime.now().strftime("%H:%M:%S")
        st.caption(f"Last updated: {last_update}")
    
    predictions = generate_predictions(generator, model, hours=prediction_hours)
    
    if page == "📊 Dashboard":
        show_dashboard(historical_data, predictions, visualizer, training_results, generator)
    elif page == "🔮 Predictions":
        show_predictions(predictions, visualizer)
    elif page == "📈 Analytics":
        show_analytics(historical_data, visualizer, model)
    elif page == "🗺️ Patrol Routes":
        show_patrol_routes(predictions, visualizer)

def show_dashboard(historical_data, predictions, visualizer, training_results, generator):
    st.header("📊 Real-Time Crime Intelligence Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_crimes = len(historical_data)
        st.metric("Total Incidents (1Y)", f"{total_crimes:,}", delta=None)
    
    with col2:
        recent_crimes = len(historical_data[historical_data['timestamp'] > datetime.now() - timedelta(days=7)])
        st.metric("Last 7 Days", f"{recent_crimes:,}", delta="-12%")
    
    with col3:
        high_risk_zones = len(predictions[predictions['risk_score'] > 0.6])
        st.metric("High Risk Zones", f"{high_risk_zones:,}", delta="↑ 5%")
    
    with col4:
        avg_risk = predictions['risk_score'].mean()
        st.metric("Avg Risk Score", f"{avg_risk:.2f}", delta="-0.05")
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🗺️ 48-Hour Crime Risk Heatmap")
        
        current_hour = datetime.now().hour
        hour_filter = st.slider(
            "Filter by Hour",
            min_value=0,
            max_value=23,
            value=current_hour,
            format="%d:00"
        )
        
        heatmap = visualizer.create_risk_heatmap(predictions, hour_filter=hour_filter)
        st.plotly_chart(heatmap, use_container_width=True)
    
    with col2:
        st.subheader("📊 Crime Type Breakdown")
        crime_pie = visualizer.create_crime_type_chart(historical_data)
        st.plotly_chart(crime_pie, use_container_width=True)
        
        st.subheader("⚡ Quick Stats")
        most_common = historical_data['crime_type'].mode()[0]
        st.info(f"**Most Common:** {most_common}")
        
        peak_hour = historical_data.groupby('hour').size().idxmax()
        st.warning(f"**Peak Hour:** {peak_hour}:00")
        
        hotspot = generator.get_hotspot_zones(historical_data, top_n=1)
        if len(hotspot) > 0:
            st.error(f"**Hotspot:** ({hotspot.iloc[0]['latitude']:.3f}, {hotspot.iloc[0]['longitude']:.3f})")
    
    st.markdown("---")
    
    st.subheader("📈 Crime Trends")
    time_series = visualizer.create_time_series_chart(historical_data)
    st.plotly_chart(time_series, use_container_width=True)

def show_predictions(predictions, visualizer):
    st.header("🔮 48-Hour Crime Predictions")
    
    st.markdown("""
    This view shows ML-powered predictions for the next 48 hours at street-level granularity.
    Risk scores range from 0 (low risk) to 1 (high risk).
    """)
    
    time_window = st.selectbox(
        "Select Time Window",
        ["Next 6 Hours", "Next 12 Hours", "Next 24 Hours", "Next 48 Hours"]
    )
    
    hours_map = {
        "Next 6 Hours": 6,
        "Next 12 Hours": 12,
        "Next 24 Hours": 24,
        "Next 48 Hours": 48
    }
    
    selected_hours = hours_map[time_window]
    now = datetime.now()
    end_time = now + timedelta(hours=selected_hours)
    filtered_predictions = predictions[
        (predictions['timestamp'] >= now) & 
        (predictions['timestamp'] <= end_time)
    ]
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("🌡️ Predictive Heatmap")
        
        heatmap = visualizer.create_risk_heatmap(filtered_predictions)
        st.plotly_chart(heatmap, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Risk Levels")
        
        total_points = len(filtered_predictions)
        high_risk = len(filtered_predictions[filtered_predictions['risk_score'] > 0.6])
        medium_risk = len(filtered_predictions[(filtered_predictions['risk_score'] > 0.3) & (filtered_predictions['risk_score'] <= 0.6)])
        low_risk = len(filtered_predictions[filtered_predictions['risk_score'] <= 0.3])
        
        st.metric("🔴 High Risk", f"{high_risk:,}", f"{high_risk/total_points*100:.1f}%" if total_points > 0 else "0%")
        st.metric("🟡 Medium Risk", f"{medium_risk:,}", f"{medium_risk/total_points*100:.1f}%" if total_points > 0 else "0%")
        st.metric("🟢 Low Risk", f"{low_risk:,}", f"{low_risk/total_points*100:.1f}%" if total_points > 0 else "0%")
        
        st.markdown("---")
        
        st.subheader("⏰ Time Analysis")
        avg_risk = filtered_predictions['risk_score'].mean() if len(filtered_predictions) > 0 else 0
        st.info(f"**Avg Risk ({time_window}):** {avg_risk:.2f}")
        
        if len(filtered_predictions) > 0:
            peak_risk_time = filtered_predictions.groupby('hour')['risk_score'].mean().idxmax()
            st.warning(f"**Peak Risk Hour:** {peak_risk_time}:00")
    
    st.markdown("---")
    
    st.subheader("🔍 High Risk Zone Details")
    
    high_risk_zones = filtered_predictions[filtered_predictions['risk_score'] > 0.6].copy()
    high_risk_zones = high_risk_zones.sort_values('risk_score', ascending=False).head(20)
    
    display_df = high_risk_zones[['timestamp', 'latitude', 'longitude', 'risk_score', 'predicted_crime_type']].copy()
    display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
    display_df['risk_score'] = display_df['risk_score'].round(3)
    display_df.columns = ['Time', 'Latitude', 'Longitude', 'Risk Score', 'Likely Crime Type']
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)

def show_analytics(historical_data, visualizer, model):
    st.header("📈 Crime Analytics & Insights")
    
    tab1, tab2, tab3 = st.tabs(["⏰ Temporal Patterns", "🏙️ Spatial Analysis", "🤖 Model Insights"])
    
    with tab1:
        st.subheader("Hourly Crime Distribution")
        hourly_chart = visualizer.create_hourly_distribution(historical_data)
        st.plotly_chart(hourly_chart, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Weekday vs Weekend")
            weekday_data = historical_data.groupby('is_weekend').size().reset_index(name='count')
            weekday_data['type'] = weekday_data['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
            
            fig = go.Figure(data=[
                go.Bar(
                    x=weekday_data['type'],
                    y=weekday_data['count'],
                    marker_color=['#4CAF50', '#FF5722']
                )
            ])
            fig.update_layout(
                plot_bgcolor='#0e1117',
                paper_bgcolor='#0e1117',
                font=dict(color='white'),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Monthly Trends")
            monthly_data = historical_data.groupby('month').size().reset_index(name='count')
            
            fig = go.Figure(data=[
                go.Scatter(
                    x=monthly_data['month'],
                    y=monthly_data['count'],
                    mode='lines',
                    line=dict(color='#2196F3', width=3)
                )
            ])
            fig.update_layout(
                plot_bgcolor='#0e1117',
                paper_bgcolor='#0e1117',
                font=dict(color='white'),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Historical Crime Locations")
        
        sample_size = min(1000, len(historical_data))
        sample_data = historical_data.sample(n=sample_size)
        
        scatter_map = visualizer.create_scatter_map(sample_data)
        st.plotly_chart(scatter_map, use_container_width=True)
        
        st.subheader("Top Crime Hotspots")
        from data_generator import CrimeDataGenerator
        generator = CrimeDataGenerator()
        hotspots = generator.get_hotspot_zones(historical_data, top_n=10)
        
        hotspots['Rank'] = range(1, len(hotspots) + 1)
        hotspots = hotspots[['Rank', 'latitude', 'longitude', 'crime_count']]
        hotspots.columns = ['Rank', 'Latitude', 'Longitude', 'Total Incidents']
        
        st.dataframe(hotspots, use_container_width=True, hide_index=True)
    
    with tab3:
        st.subheader("Feature Importance")
        
        importance_df = model.get_feature_importance()
        
        fig = go.Figure(data=[
            go.Bar(
                x=importance_df['importance'],
                y=importance_df['feature'],
                orientation='h',
                marker_color='#9C27B0'
            )
        ])
        fig.update_layout(
            plot_bgcolor='#0e1117',
            paper_bgcolor='#0e1117',
            font=dict(color='white'),
            height=400,
            xaxis_title='Importance Score',
            yaxis_title='Feature'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        **Feature Descriptions:**
        - **hour**: Hour of day (0-23)
        - **day_of_week**: Day of week (0=Monday, 6=Sunday)
        - **is_weekend**: Binary flag for weekend
        - **is_night**: Binary flag for nighttime (10pm-4am)
        - **temperature**: Temperature in Fahrenheit
        - **latitude/longitude**: Geographic coordinates
        - **weather_encoded**: Weather condition
        """)

def show_patrol_routes(predictions, visualizer):
    st.header("🗺️ AI-Optimized Patrol Routes")
    
    st.markdown("""
    Patrol routes are optimized to maximize coverage of high-risk zones while minimizing travel distance.
    Routes are calculated based on predicted crime risk for the next 48 hours.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("⚙️ Route Configuration")
        
        num_routes = st.slider("Number of Routes", 1, 5, 3)
        points_per_route = st.slider("Stops per Route", 3, 12, 8)
        
        if st.button("🔄 Generate New Routes", type="primary"):
            st.cache_data.clear()
            st.rerun()
    
    optimizer = PatrolRouteOptimizer(
        num_routes=num_routes,
        points_per_route=points_per_route
    )
    
    routes = optimizer.optimize_routes(predictions)
    
    with col1:
        st.subheader("🗺️ Route Visualization")
        route_map = visualizer.create_route_map(routes, predictions)
        st_folium(route_map, width=800, height=600)
    
    st.markdown("---")
    
    st.subheader("📊 Route Summary")
    
    route_summary = optimizer.get_route_summary(routes)
    st.dataframe(route_summary, use_container_width=True, hide_index=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_distance = sum([r['total_distance_km'] for r in routes])
        st.metric("Total Distance", f"{total_distance:.1f} km")
    
    with col2:
        avg_coverage = sum([r['risk_coverage'] for r in routes]) / len(routes)
        st.metric("Avg Risk Coverage", f"{avg_coverage:.1f}%")
    
    with col3:
        total_stops = sum([r['num_stops'] for r in routes])
        st.metric("Total Patrol Stops", total_stops)
    
    st.markdown("---")
    
    st.subheader("📝 Detailed Route Information")
    
    for route in routes:
        with st.expander(f"🚔 Route {route['route_id']} Details"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Distance", f"{route['total_distance_km']} km")
            with col2:
                st.metric("Risk Coverage", f"{route['risk_coverage']}%")
            with col3:
                st.metric("Stops", route['num_stops'])
            
            st.markdown("**Route Coordinates:**")
            route_df = pd.DataFrame(route['points'], columns=['Latitude', 'Longitude'])
            route_df['Stop'] = ['Start'] + [f'Stop {i}' for i in range(1, len(route_df)-1)] + ['Return to Start']
            route_df = route_df[['Stop', 'Latitude', 'Longitude']]
            st.dataframe(route_df, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()

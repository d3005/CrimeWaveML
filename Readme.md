# Overview

CrimeWaveML is an AI-powered urban crime prediction and patrol optimization platform built with Streamlit. The application demonstrates proactive policing capabilities through ML-powered 48-hour crime forecasting, interactive risk heatmaps, and optimized patrol route generation. Currently operating with realistic synthetic data, the system is designed for easy integration with real crime databases, social media feeds, and 911 call data in production environments.

**Current Status:** MVP Complete - All core features functional and tested
**Last Updated:** November 2, 2025

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Application Framework
- **Frontend**: Streamlit-based web application with custom CSS styling for a dark theme
- **Design Pattern**: Single-page application with cached data and model loading for performance
- **State Management**: Streamlit's native caching system (`@st.cache_resource`) to persist generated data and trained models across user sessions

## Machine Learning Pipeline
- **Algorithm**: XGBoost classifier for crime type and severity prediction
- **Feature Engineering**: Time-based features (hour, day of week, month, weekend/night indicators), weather conditions, and geospatial coordinates (latitude/longitude)
- **Preprocessing**: Label encoding for categorical variables (weather conditions, crime types)
- **Training Strategy**: 80/20 train-test split with configurable XGBoost hyperparameters (100 estimators, max depth 6, learning rate 0.1)

The ML model predicts crime patterns based on temporal and spatial features, enabling proactive resource allocation rather than reactive policing.

## Data Architecture
- **Data Generation**: Synthetic crime data generator that creates realistic patterns based on time of day, day of week, and seasonal factors
- **Crime Types**: Seven categories including Theft, Assault, Burglary, Vandalism, Vehicle Theft, Robbery, and Drug Offense
- **Temporal Distribution**: Crime probability varies by time period (higher at night: 22:00-04:00, moderate during evening/early morning, lower during daytime)
- **Spatial Distribution**: Normal distribution around configurable city center with adjustable radius
- **Default Dataset**: 5,000 records spanning 365 days for model training

## Route Optimization
- **Algorithm**: Greedy nearest-neighbor approach with risk-weighted scoring
- **Optimization Criteria**: Balances proximity to current location with crime risk scores
- **Route Structure**: Multiple patrol routes (default 3) with configurable waypoints per route (default 8)
- **High-Risk Zone Detection**: Aggregates predictions to identify zones with risk scores > 0.5, focusing patrol resources on highest-risk areas

## Visualization System
- **Heat Mapping**: Plotly-based density maps showing crime risk distribution across geographic areas
- **Map Style**: Carto Dark Matter for better visibility of risk indicators
- **Color Scheme**: Green (low risk) → Yellow → Orange → Red (high risk) gradient
- **Interactive Features**: Hover tooltips displaying risk scores and coordinates, time-based filtering capabilities
- **Additional Visualization**: Folium integration (via streamlit-folium) for alternative mapping approaches

# External Dependencies

## Core Libraries
- **Streamlit**: Web application framework and UI components
- **Pandas & NumPy**: Data manipulation and numerical operations
- **Scikit-learn**: Data preprocessing (LabelEncoder), model evaluation (train_test_split, metrics), and utilities
- **XGBoost**: Gradient boosting classifier for crime prediction

## Visualization
- **Plotly**: Interactive charts and density heat maps (graph_objects, express)
- **Folium**: Leaflet-based mapping with heat map plugin support
- **streamlit-folium**: Bridge component for rendering Folium maps in Streamlit

## Spatial Analysis
- **SciPy**: Spatial distance calculations (cdist) for route optimization

## Data & Time Handling
- **datetime**: Temporal feature engineering and data generation
- **random**: Controlled randomization with seeded generators for reproducibility

## Current Limitations & Future Enhancements

**Current State (MVP):**
- Synthetic crime data generation (5,000 records, 365-day history)
- In-memory storage with session-based caching
- Mock weather conditions and temporal patterns
- Simulated real-time updates via cache refresh

**Planned Enhancements (Next Phase):**
1. **PostgreSQL with PostGIS** - Production-grade geospatial database for real crime data storage and complex spatial queries
2. **External Data Integration** - Social media sentiment analysis, economic indicators (unemployment, eviction rates), event calendars
3. **Apache Kafka Streaming** - Real-time 911 call clustering, anomaly detection, and live event processing
4. **Community Portal** - Privacy-protected transparency dashboard for public crime statistics and prevention metrics
5. **Advanced Route Optimization** - Multi-objective algorithms considering response time, officer safety, and resource constraints

## Testing & Quality Assurance

**Test Status:** ✅ All MVP features verified via end-to-end testing
- Dashboard: Metrics, heatmaps, analytics working correctly
- Predictions: Time window filtering (6/12/24/48 hours) accurate
- Analytics: All three tabs (Temporal, Spatial, Model Insights) functional
- Patrol Routes: Dynamic route generation with configurable parameters working

**Known Minor Issues:**
- Plotly mapbox deprecation warnings (informational, no functional impact)
- WebGL initialization warnings in console (does not affect user experience)
- Non-blocking LSP type hint warning in route display code
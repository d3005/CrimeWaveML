import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap

class CrimeVisualizer:
    def __init__(self):
        self.color_scale = [
            [0, '#00ff00'],
            [0.3, '#ffff00'],
            [0.6, '#ff9900'],
            [1, '#ff0000']
        ]
    
    def create_risk_heatmap(self, predictions, hour_filter=None):
        if hour_filter is not None:
            predictions = predictions[predictions['hour'] == hour_filter]
        
        predictions_agg = predictions.groupby(['latitude', 'longitude'])['risk_score'].mean().reset_index()
        
        fig = go.Figure(data=go.Densitymapbox(
            lat=predictions_agg['latitude'],
            lon=predictions_agg['longitude'],
            z=predictions_agg['risk_score'],
            radius=15,
            colorscale=self.color_scale,
            showscale=True,
            colorbar=dict(
                title="Risk Score",
                x=1.02
            ),
            hovertemplate='<b>Risk Score:</b> %{z:.2f}<br><b>Lat:</b> %{lat:.4f}<br><b>Lon:</b> %{lon:.4f}<extra></extra>'
        ))
        
        center_lat = predictions_agg['latitude'].mean()
        center_lon = predictions_agg['longitude'].mean()
        
        fig.update_layout(
            mapbox=dict(
                style='carto-darkmatter',
                center=dict(lat=center_lat, lon=center_lon),
                zoom=11
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            height=600,
            paper_bgcolor='#0e1117',
            font=dict(color='white')
        )
        
        return fig
    
    def create_scatter_map(self, data, color_column='crime_type', size_column=None):
        fig = px.scatter_mapbox(
            data,
            lat='latitude',
            lon='longitude',
            color=color_column,
            size=size_column if size_column else [5] * len(data),
            hover_data=['crime_type', 'timestamp'] if 'crime_type' in data.columns else None,
            zoom=11,
            height=600,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        
        center_lat = data['latitude'].mean()
        center_lon = data['longitude'].mean()
        
        fig.update_layout(
            mapbox_style='carto-darkmatter',
            mapbox=dict(center=dict(lat=center_lat, lon=center_lon)),
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor='#0e1117',
            font=dict(color='white'),
            showlegend=True
        )
        
        return fig
    
    def create_time_series_chart(self, historical_data):
        daily_counts = historical_data.groupby(
            historical_data['timestamp'].dt.date
        ).size().reset_index(name='crime_count')
        daily_counts.columns = ['date', 'crime_count']
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=daily_counts['date'],
            y=daily_counts['crime_count'],
            mode='lines',
            name='Daily Crime Count',
            line=dict(color='#ff6b6b', width=2),
            fill='tozeroy',
            fillcolor='rgba(255, 107, 107, 0.2)'
        ))
        
        fig.update_layout(
            title='Crime Trends Over Time',
            xaxis_title='Date',
            yaxis_title='Number of Incidents',
            hovermode='x unified',
            plot_bgcolor='#0e1117',
            paper_bgcolor='#0e1117',
            font=dict(color='white'),
            height=400
        )
        
        fig.update_xaxes(showgrid=True, gridcolor='#333')
        fig.update_yaxes(showgrid=True, gridcolor='#333')
        
        return fig
    
    def create_hourly_distribution(self, historical_data):
        hourly_counts = historical_data.groupby('hour').size().reset_index(name='count')
        
        fig = go.Figure(data=[
            go.Bar(
                x=hourly_counts['hour'],
                y=hourly_counts['count'],
                marker=dict(
                    color=hourly_counts['count'],
                    colorscale='Reds',
                    showscale=True,
                    colorbar=dict(title="Incidents")
                ),
                hovertemplate='<b>Hour:</b> %{x}:00<br><b>Incidents:</b> %{y}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            title='Crime Distribution by Hour of Day',
            xaxis_title='Hour',
            yaxis_title='Number of Incidents',
            plot_bgcolor='#0e1117',
            paper_bgcolor='#0e1117',
            font=dict(color='white'),
            height=400,
            xaxis=dict(tickmode='linear', tick0=0, dtick=2)
        )
        
        fig.update_xaxes(showgrid=True, gridcolor='#333')
        fig.update_yaxes(showgrid=True, gridcolor='#333')
        
        return fig
    
    def create_crime_type_chart(self, historical_data):
        crime_counts = historical_data['crime_type'].value_counts().reset_index()
        crime_counts.columns = ['crime_type', 'count']
        
        fig = go.Figure(data=[
            go.Pie(
                labels=crime_counts['crime_type'],
                values=crime_counts['count'],
                hole=0.4,
                marker=dict(colors=px.colors.qualitative.Set2),
                textposition='inside',
                textinfo='percent+label'
            )
        ])
        
        fig.update_layout(
            title='Crime Type Distribution',
            plot_bgcolor='#0e1117',
            paper_bgcolor='#0e1117',
            font=dict(color='white'),
            height=400,
            showlegend=False
        )
        
        return fig
    
    def create_route_map(self, routes, risk_predictions):
        center_lat = risk_predictions['latitude'].mean()
        center_lon = risk_predictions['longitude'].mean()
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='CartoDB dark_matter'
        )
        
        high_risk = risk_predictions[risk_predictions['risk_score'] > 0.5]
        if len(high_risk) > 0:
            heat_data = [[row['latitude'], row['longitude'], row['risk_score']] 
                        for _, row in high_risk.iterrows()]
            HeatMap(heat_data, radius=15, blur=25, max_zoom=13).add_to(m)
        
        colors = ['#ff0000', '#00ff00', '#0000ff', '#ffff00', '#ff00ff']
        
        for idx, route in enumerate(routes):
            points = route['points']
            color = colors[idx % len(colors)]
            
            route_coords = [(p[0], p[1]) for p in points]
            
            folium.PolyLine(
                route_coords,
                color=color,
                weight=4,
                opacity=0.8,
                popup=f"Route {route['route_id']}<br>Distance: {route['total_distance_km']} km<br>Coverage: {route['risk_coverage']}%"
            ).add_to(m)
            
            for i, point in enumerate(points):
                if i == 0:
                    icon_color = 'green'
                    icon_name = 'play'
                    label = 'Start'
                elif i == len(points) - 1:
                    icon_color = 'red'
                    icon_name = 'stop'
                    label = 'End'
                else:
                    icon_color = 'blue'
                    icon_name = 'info-sign'
                    label = f'Stop {i}'
                
                folium.Marker(
                    location=[point[0], point[1]],
                    popup=f"Route {route['route_id']} - {label}",
                    icon=folium.Icon(color=icon_color, icon=icon_name)
                ).add_to(m)
        
        return m
    
    def create_heatmap_animation_data(self, predictions, num_hours=24):
        animation_frames = []
        
        for hour in range(num_hours):
            hour_data = predictions[predictions['hour'] == hour]
            if len(hour_data) > 0:
                animation_frames.append({
                    'hour': hour,
                    'data': hour_data
                })
        
        return animation_frames

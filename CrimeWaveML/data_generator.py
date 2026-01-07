import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class CrimeDataGenerator:
    def __init__(self, city_center=(40.7128, -74.0060), city_radius=0.1):
        self.city_center = city_center
        self.city_radius = city_radius
        self.crime_types = [
            'Theft', 'Assault', 'Burglary', 'Vandalism', 
            'Vehicle Theft', 'Robbery', 'Drug Offense'
        ]
        self.weather_conditions = ['Clear', 'Rain', 'Cloudy', 'Fog']
        
    def generate_historical_data(self, n_records=5000, days_back=365):
        np.random.seed(42)
        random.seed(42)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        data = []
        
        for _ in range(n_records):
            random_days = random.randint(0, days_back)
            timestamp = start_date + timedelta(
                days=random_days,
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            month = timestamp.month
            
            lat_offset = np.random.normal(0, self.city_radius * 0.5)
            lon_offset = np.random.normal(0, self.city_radius * 0.5)
            
            if hour >= 22 or hour <= 4:
                crime_prob = 0.4
                crime_type_weights = [0.25, 0.20, 0.30, 0.10, 0.10, 0.03, 0.02]
            elif hour >= 18 or hour <= 6:
                crime_prob = 0.3
                crime_type_weights = [0.30, 0.15, 0.25, 0.10, 0.12, 0.05, 0.03]
            else:
                crime_prob = 0.2
                crime_type_weights = [0.35, 0.10, 0.15, 0.20, 0.10, 0.05, 0.05]
            
            if day_of_week >= 5:
                crime_prob *= 1.3
            
            crime_type = np.random.choice(self.crime_types, p=crime_type_weights)
            
            weather = np.random.choice(
                self.weather_conditions,
                p=[0.5, 0.2, 0.2, 0.1]
            )
            
            temperature = 50 + 30 * np.sin((month - 1) * np.pi / 6) + np.random.normal(0, 5)
            
            if weather == 'Rain':
                crime_prob *= 0.8
            
            latitude = self.city_center[0] + lat_offset
            longitude = self.city_center[1] + lon_offset
            
            data.append({
                'timestamp': timestamp,
                'latitude': latitude,
                'longitude': longitude,
                'crime_type': crime_type,
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month,
                'is_weekend': 1 if day_of_week >= 5 else 0,
                'is_night': 1 if (hour >= 22 or hour <= 4) else 0,
                'weather': weather,
                'temperature': temperature,
                'crime_severity': np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def generate_future_predictions(self, hours_ahead=48):
        np.random.seed(int(datetime.now().timestamp()))
        
        start_time = datetime.now()
        predictions = []
        
        grid_points_lat = np.linspace(
            self.city_center[0] - self.city_radius,
            self.city_center[0] + self.city_radius,
            20
        )
        grid_points_lon = np.linspace(
            self.city_center[1] - self.city_radius,
            self.city_center[1] + self.city_radius,
            20
        )
        
        for hour_offset in range(hours_ahead):
            prediction_time = start_time + timedelta(hours=hour_offset)
            hour = prediction_time.hour
            day_of_week = prediction_time.weekday()
            
            for lat in grid_points_lat:
                for lon in grid_points_lon:
                    base_risk = 0.3
                    
                    if hour >= 22 or hour <= 4:
                        base_risk *= 1.5
                    elif hour >= 18 or hour <= 6:
                        base_risk *= 1.2
                    
                    if day_of_week >= 5:
                        base_risk *= 1.3
                    
                    distance_from_center = np.sqrt(
                        (lat - self.city_center[0])**2 + 
                        (lon - self.city_center[1])**2
                    )
                    location_factor = 1 + 0.3 * np.exp(-distance_from_center * 20)
                    
                    risk_score = base_risk * location_factor + np.random.normal(0, 0.1)
                    risk_score = np.clip(risk_score, 0, 1)
                    
                    predictions.append({
                        'timestamp': prediction_time,
                        'latitude': lat,
                        'longitude': lon,
                        'risk_score': risk_score,
                        'hour': hour,
                        'day_of_week': day_of_week
                    })
        
        return pd.DataFrame(predictions)
    
    def get_hotspot_zones(self, historical_data, top_n=10):
        grid_size = 0.01
        
        historical_data['lat_grid'] = (historical_data['latitude'] / grid_size).round() * grid_size
        historical_data['lon_grid'] = (historical_data['longitude'] / grid_size).round() * grid_size
        
        hotspots = historical_data.groupby(['lat_grid', 'lon_grid']).size().reset_index(name='crime_count')
        hotspots = hotspots.nlargest(top_n, 'crime_count')
        
        hotspots['latitude'] = hotspots['lat_grid']
        hotspots['longitude'] = hotspots['lon_grid']
        
        return hotspots[['latitude', 'longitude', 'crime_count']]

import numpy as np
import pandas as pd

class PatrolRouteOptimizer:
    def __init__(self, num_routes=3, points_per_route=8):
        self.num_routes = num_routes
        self.points_per_route = points_per_route
    
    def optimize_routes(self, risk_predictions, patrol_start_locations=None):
        high_risk_zones = risk_predictions[risk_predictions['risk_score'] > 0.5].copy()
        
        if len(high_risk_zones) == 0:
            high_risk_zones = risk_predictions.nlargest(20, 'risk_score')
        
        high_risk_zones = high_risk_zones.groupby(['latitude', 'longitude'])['risk_score'].mean().reset_index()
        high_risk_zones = high_risk_zones.nlargest(min(30, len(high_risk_zones)), 'risk_score')
        
        if patrol_start_locations is None:
            city_center_lat = risk_predictions['latitude'].mean()
            city_center_lon = risk_predictions['longitude'].mean()
            patrol_start_locations = [
                (city_center_lat + 0.02 * np.cos(i * 2 * np.pi / self.num_routes),
                 city_center_lon + 0.02 * np.sin(i * 2 * np.pi / self.num_routes))
                for i in range(self.num_routes)
            ]
        
        routes = []
        
        for route_idx, start_loc in enumerate(patrol_start_locations):
            route_points = [start_loc]
            available_zones = high_risk_zones.copy()
            
            current_location = start_loc
            
            for _ in range(min(self.points_per_route - 1, len(available_zones))):
                distances = np.sqrt(
                    (available_zones['latitude'] - current_location[0])**2 +
                    (available_zones['longitude'] - current_location[1])**2
                )
                
                scores = available_zones['risk_score'] / (distances + 0.001)
                
                best_idx = scores.idxmax()
                next_point = (
                    available_zones.loc[best_idx, 'latitude'],
                    available_zones.loc[best_idx, 'longitude']
                )
                
                route_points.append(next_point)
                current_location = next_point
                available_zones = available_zones.drop(best_idx)
                
                if len(available_zones) == 0:
                    break
            
            route_points.append(start_loc)
            
            total_distance = self._calculate_route_distance(route_points)
            
            covered_risk = self._calculate_covered_risk(
                route_points, 
                high_risk_zones
            )
            
            routes.append({
                'route_id': route_idx + 1,
                'points': route_points,
                'total_distance_km': total_distance,
                'risk_coverage': covered_risk,
                'num_stops': len(route_points) - 1
            })
        
        return routes
    
    def _calculate_route_distance(self, points):
        total_distance = 0
        for i in range(len(points) - 1):
            lat1, lon1 = points[i]
            lat2, lon2 = points[i + 1]
            
            distance = np.sqrt((lat2 - lat1)**2 + (lon2 - lon1)**2)
            distance_km = distance * 111
            total_distance += distance_km
        
        return round(total_distance, 2)
    
    def _calculate_covered_risk(self, route_points, risk_zones, coverage_radius=0.01):
        covered_risk = 0
        
        for _, zone in risk_zones.iterrows():
            zone_point = (zone['latitude'], zone['longitude'])
            
            for route_point in route_points:
                distance = np.sqrt(
                    (zone_point[0] - route_point[0])**2 +
                    (zone_point[1] - route_point[1])**2
                )
                
                if distance <= coverage_radius:
                    covered_risk += zone['risk_score']
                    break
        
        max_risk = risk_zones['risk_score'].sum()
        return round((covered_risk / max_risk) * 100, 1) if max_risk > 0 else 0
    
    def get_route_summary(self, routes):
        summary = []
        
        for route in routes:
            summary.append({
                'Route ID': f"Route {route['route_id']}",
                'Stops': route['num_stops'],
                'Distance (km)': route['total_distance_km'],
                'Risk Coverage (%)': route['risk_coverage']
            })
        
        return pd.DataFrame(summary)

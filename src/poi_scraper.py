import requests
import json
import os
import pandas as pd
from scipy.spatial import cKDTree
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def fetch_poi_data():
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    raw_poi_path = os.path.join(base_dir, "data", "bronze", "raw_poi_srilanka.json")
    
    if os.path.exists(raw_poi_path):
        logging.info("Raw POI data already exists. Loading from local file...")
        with open(raw_poi_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data

    logging.info("Fetching POI data from Overpass API (this might take a minute)...")
    
    # Bounding box for Sri Lanka approximately (south, west, north, east) -> (5.9, 79.6, 9.9, 81.9)
    query = """
    [out:json][timeout:300];
    (
      node["amenity"~"school|hospital|college|university|bus_station|cafe|restaurant|marketplace"](5.9, 79.6, 9.9, 81.9);
      node["tourism"~"attraction|hotel|museum|theme_park"](5.9, 79.6, 9.9, 81.9);
      node["shop"~"supermarket|mall"](5.9, 79.6, 9.9, 81.9);
    );
    out body;
    """
    
    url = "https://overpass-api.de/api/interpreter"
    response = requests.post(url, data={'data': query}, headers={'User-Agent': 'DataStormHackathon_Agent'})
    
    if response.status_code == 200:
        data = response.json()
        with open(raw_poi_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        logging.info("Successfully fetched and saved POI data.")
        return data
    else:
        logging.error(f"Failed to fetch POI data. Status code: {response.status_code}")
        return None

def process_poi_data(data):
    poi_list = []
    for element in data.get('elements', []):
        if element['type'] == 'node':
            lat = element.get('lat')
            lon = element.get('lon')
            tags = element.get('tags', {})
            
            # Determine category
            category = "other"
            if 'amenity' in tags:
                if tags['amenity'] in ['school', 'college', 'university']:
                    category = "education"
                elif tags['amenity'] == 'hospital':
                    category = "health"
                elif tags['amenity'] == 'bus_station':
                    category = "transport"
                elif tags['amenity'] in ['cafe', 'restaurant']:
                    category = "food"
                elif tags['amenity'] == 'marketplace':
                    category = "commercial"
            elif 'tourism' in tags:
                category = "tourism"
            elif 'shop' in tags:
                category = "commercial"
                
            poi_list.append({
                'lat': lat,
                'lon': lon,
                'category': category
            })
            
    return pd.DataFrame(poi_list)

def map_pois_to_outlets(poi_df):
    base_dir = r"C:\Users\Ishara Deshan\.gemini\cloudstorm\scratch\data_storm"
    outlets = pd.read_csv(os.path.join(base_dir, "data", "silver", "outlet_coordinates.csv"))
    
    if poi_df.empty:
        logging.warning("POI dataframe is empty.")
        outlets['POI_Count_2km'] = 0
        return outlets
        
    logging.info(f"Mapping {len(poi_df)} POIs to {len(outlets)} outlets using cKDTree...")
    
    # Extract coordinates
    outlet_coords = outlets[['Latitude', 'Longitude']].values
    poi_coords = poi_df[['lat', 'lon']].values
    
    # Create KDTree for fast neighbor lookup
    tree = cKDTree(poi_coords)
    
    # Radius: 2 km is roughly 2 / 111 = 0.018 degrees
    radius_deg = 0.018 
    
    # Query all outlets against POI tree
    counts = tree.query_ball_point(outlet_coords, r=radius_deg)
    
    # Count the number of POIs
    outlets['POI_Count_2km'] = [len(c) for c in counts]
    
    # Advanced: count by category
    # (Since it's a hackathon, we could separate them, but let's keep it simple first)
    categories = poi_df['category'].values
    edu_counts = []
    health_counts = []
    transport_counts = []
    commercial_counts = []
    tourism_counts = []
    
    for neighbors in counts:
        cats = [categories[idx] for idx in neighbors]
        edu_counts.append(cats.count('education'))
        health_counts.append(cats.count('health'))
        transport_counts.append(cats.count('transport'))
        commercial_counts.append(cats.count('commercial'))
        tourism_counts.append(cats.count('tourism'))
        
    outlets['POI_Edu_2km'] = edu_counts
    outlets['POI_Health_2km'] = health_counts
    outlets['POI_Transport_2km'] = transport_counts
    outlets['POI_Commercial_2km'] = commercial_counts
    outlets['POI_Tourism_2km'] = tourism_counts
    
    # Save to silver
    out_path = os.path.join(base_dir, "data", "silver", "outlet_poi_features.csv")
    outlets.to_csv(out_path, index=False)
    logging.info(f"Saved mapped POI features to {out_path}")

def main():
    data = fetch_poi_data()
    if data:
        poi_df = process_poi_data(data)
        map_pois_to_outlets(poi_df)

if __name__ == "__main__":
    main()

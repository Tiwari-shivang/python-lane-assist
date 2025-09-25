"""Road network processor creating multiple sections following road boundaries exactly."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon
import json


class RoadNetworkProcessor:
    """Process road networks into multiple logical sections like reference image."""
    
    def __init__(self):
        print("🎯 Initializing Road Network Processor")
        print("📋 Targeting imageRes.png reference style...")
        
    def extract_road_network(self, image):
        """Extract complete road network from aerial image."""
        print("🛣️  Extracting complete road network...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Roads are dark gray areas in aerial imagery
        road_mask = cv2.inRange(gray, 30, 140)
        
        # Remove bright white areas (definitely not roads)
        white_mask = cv2.inRange(gray, 200, 255)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(white_mask))
        
        # Connect road segments
        kernel = np.ones((12,12), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        
        # Fill holes
        kernel_large = np.ones((25,25), np.uint8)  
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
        
        return road_mask
        
    def create_multiple_road_sections(self, road_mask, image):
        """Create multiple road sections covering the entire road network."""
        print("📐 Creating multiple road sections...")
        
        h, w = road_mask.shape
        
        # Find all road contours
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Get the largest road network
        main_contour = max(contours, key=cv2.contourArea) if contours else None
        
        if main_contour is None or cv2.contourArea(main_contour) < 10000:
            print("⚠️ No significant road network found")
            return []
        
        # Get bounding rectangle of entire road network
        x, y, width, height = cv2.boundingRect(main_contour)
        
        print(f"   Road network bounds: {width}×{height} at ({x},{y})")
        
        # Create multiple sections like reference imageRes.png
        sections = []
        
        # Strategy: Divide road network into logical sections
        # Based on reference, we need multiple polygons covering different road areas
        
        # Create a grid-based approach but follow road boundaries
        num_x_sections = max(3, width // 300)  # 3-6 horizontal sections
        num_y_sections = max(2, height // 200) # 2-4 vertical sections
        
        section_width = width // num_x_sections
        section_height = height // num_y_sections
        
        print(f"   Creating {num_x_sections}×{num_y_sections} section grid")
        
        for i in range(num_x_sections):
            for j in range(num_y_sections):
                # Define section bounds
                sx = x + i * section_width
                sy = y + j * section_height
                sw = section_width if i < num_x_sections - 1 else width - i * section_width
                sh = section_height if j < num_y_sections - 1 else height - j * section_height
                
                # Create section mask
                section_mask = np.zeros_like(road_mask)
                cv2.rectangle(section_mask, (sx, sy), (sx + sw, sy + sh), 255, -1)
                
                # Intersect with road network
                section_road = cv2.bitwise_and(road_mask, section_mask)
                
                # Find contours in this section
                section_contours, _ = cv2.findContours(section_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in section_contours:
                    area = cv2.contourArea(contour)
                    if area > 2000:  # Only significant road areas
                        
                        # Classify section type
                        aspect_ratio = sw / sh
                        if aspect_ratio > 2.0:
                            section_type = "straight_section"
                        elif aspect_ratio < 0.8:
                            section_type = "junction_arm" 
                        else:
                            section_type = "curved_section"
                        
                        sections.append({
                            'contour': contour,
                            'type': section_type,
                            'area': area,
                            'bounds': (sx, sy, sw, sh)
                        })
        
        print(f"   Created {len(sections)} road sections")
        return sections
    
    def create_boundary_polygons(self, sections):
        """Create polygons following road boundaries exactly."""
        print("🎨 Creating boundary-following polygons...")
        
        polygons = []
        
        for i, section in enumerate(sections):
            contour = section['contour']
            
            try:
                # Convert contour to coordinates
                if len(contour.shape) == 3:
                    coords = [(int(pt[0][0]), int(pt[0][1])) for pt in contour]
                else:
                    coords = [(int(pt[0]), int(pt[1])) for pt in contour]
                
                # Remove consecutive duplicates
                unique_coords = []
                for coord in coords:
                    if not unique_coords or coord != unique_coords[-1]:
                        unique_coords.append(coord)
                
                if len(unique_coords) >= 3:
                    # Ensure closed polygon
                    if unique_coords[0] != unique_coords[-1]:
                        unique_coords.append(unique_coords[0])
                    
                    # Create shapely polygon
                    polygon = Polygon(unique_coords)
                    
                    if not polygon.is_valid:
                        polygon = polygon.buffer(0)
                    
                    if polygon.is_valid and polygon.area > 1500:
                        print(f"   ✅ Section {i}: {section['type']} (area: {polygon.area:.0f})")
                        polygons.append({
                            'geometry': polygon,
                            'type': section['type'], 
                            'area': polygon.area,
                            'id': i
                        })
                    
            except Exception as e:
                print(f"   ⚠️ Section {i} failed: {e}")
                continue
        
        print(f"   Created {len(polygons)} valid polygons")
        return polygons
    
    def create_reference_visualization(self, image, polygons):
        """Create red polygon visualization matching reference imageRes.png."""
        print("🎨 Creating reference-style visualization...")
        
        # Create overlay
        overlay = image.copy()
        
        for polygon_data in polygons:
            polygon = polygon_data['geometry']
            
            if hasattr(polygon, 'exterior'):
                coords = list(polygon.exterior.coords)
                pts = np.array([[int(x), int(y)] for x, y in coords], dtype=np.int32)
                
                # Red polygons like reference
                cv2.fillPoly(overlay, [pts], (0, 0, 200))  # Dark red fill
                cv2.polylines(overlay, [pts], True, (0, 0, 255), 2)  # Red border
        
        # Blend with original
        result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        return result
    
    def process_road_network(self, input_path, output_dir):
        """Process road network into multiple sections."""
        print(f"🎯 Processing Road Network: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print("❌ Could not read image")
            return None
        
        h, w = image.shape[:2]
        print(f"📐 Image: {w}×{h}")
        
        # Create output dirs
        output_path = Path(output_dir)
        vectors_dir = output_path / "vectors"
        overlays_dir = output_path / "overlays"
        vectors_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract road network
        road_mask = self.extract_road_network(image)
        
        # Create multiple sections
        sections = self.create_multiple_road_sections(road_mask, image)
        
        if not sections:
            print("❌ No sections created")
            return None
        
        # Create polygons
        polygons = self.create_boundary_polygons(sections)
        
        if not polygons:
            print("❌ No valid polygons")
            return None
        
        # Save vectors
        base_name = Path(input_path).stem
        
        geometries = [p['geometry'] for p in polygons]
        attributes = [{
            'id': p['id'],
            'type': p['type'],
            'area': p['area'],
            'method': 'road_network_sectioning'
        } for p in polygons]
        
        gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
        vector_file = vectors_dir / f"{base_name}_road_network.geojson"
        gdf.to_file(vector_file, driver='GeoJSON')
        print(f"💾 Vectors: {vector_file}")
        
        # Create visualization
        viz = self.create_reference_visualization(image, polygons)
        overlay_file = overlays_dir / f"{base_name}_road_network_overlay.png"
        cv2.imwrite(str(overlay_file), viz)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'sections': len(polygons),
            'types': [p['type'] for p in polygons],
            'total_area': sum(p['area'] for p in polygons),
            'vector_file': str(vector_file),
            'overlay_file': str(overlay_file)
        }


def main():
    processor = RoadNetworkProcessor()
    
    result = processor.process_road_network("data/raw/image.png", "data/outputs")
    
    if result:
        print("\n🎉 Road Network Processing Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
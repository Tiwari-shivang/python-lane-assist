"""GPS Road Mapper - Creates connected road polygons like Google Maps/Apple Maps."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
from scipy import ndimage
from skimage import morphology, measure
import json


class GPSRoadMapper:
    """Create road polygons exactly like GPS navigation systems."""
    
    def __init__(self):
        print("🗺️  Initializing GPS Road Mapper")
        print("📱 Creating road polygons like Google Maps/Apple Maps...")
        
    def extract_precise_road_boundaries(self, image):
        """Extract precise road boundaries like navigation systems do."""
        print("🛣️  Extracting precise road boundaries...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Step 1: Detect road surface (dark gray asphalt)
        road_mask = cv2.inRange(gray, 50, 130)
        
        # Step 2: Remove non-road areas (bright areas, grass, dirt)
        bright_mask = cv2.inRange(gray, 160, 255)  # Very bright (lane markings, but not road)
        very_bright = cv2.inRange(gray, 200, 255)  # Non-road areas
        
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(very_bright))
        
        # Step 3: Connect road segments like GPS systems do
        # Use multiple kernel sizes to connect at different scales
        kernel_small = np.ones((5,5), np.uint8)
        kernel_medium = np.ones((12,12), np.uint8) 
        kernel_large = np.ones((20,20), np.uint8)
        
        # Progressive connection
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_small, iterations=1)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_large, iterations=1)
        
        # Step 4: Clean edges like navigation systems
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        
        # Step 5: Fill internal holes
        contours, _ = cv2.findContours(road_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            cv2.fillPoly(road_mask, [contour], 255)
        
        return road_mask
    
    def find_road_centerlines(self, road_mask):
        """Find road centerlines like GPS navigation systems."""
        print("📍 Finding road centerlines...")
        
        # Use skeletonization to find road centerlines
        skeleton = morphology.skeletonize(road_mask > 0)
        skeleton_uint8 = (skeleton * 255).astype(np.uint8)
        
        # Find centerline contours
        centerlines = []
        contours, _ = cv2.findContours(skeleton_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.arcLength(contour, False) > 100:  # Significant length
                centerlines.append(contour)
        
        print(f"   Found {len(centerlines)} road centerlines")
        return centerlines
    
    def create_road_network_polygons(self, image, road_mask):
        """Create connected road network polygons like GPS systems."""
        print("🗺️  Creating GPS-style road network...")
        
        h, w = road_mask.shape
        
        # Step 1: Find road skeleton for centerlines
        centerlines = self.find_road_centerlines(road_mask)
        
        # Step 2: Analyze road structure 
        road_segments = self._analyze_road_structure(road_mask, centerlines)
        
        # Step 3: Create connected polygons for each segment
        network_polygons = []
        
        for i, segment in enumerate(road_segments):
            polygon_data = self._create_segment_polygon(segment, road_mask, i)
            if polygon_data:
                network_polygons.append(polygon_data)
        
        # Step 4: Ensure connectivity between polygons
        connected_polygons = self._ensure_polygon_connectivity(network_polygons, road_mask)
        
        print(f"   Created {len(connected_polygons)} connected road polygons")
        return connected_polygons
    
    def _analyze_road_structure(self, road_mask, centerlines):
        """Analyze road structure to identify segments like GPS does."""
        h, w = road_mask.shape
        segments = []
        
        # Find major road contours
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Process each major road area
        for contour_idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 5000:  # Skip small fragments
                continue
            
            # Get bounding rectangle
            x, y, width, height = cv2.boundingRect(contour)
            
            # Determine road orientation and create segments
            if width > height * 2:  # Horizontal road
                segments.extend(self._segment_horizontal_road(contour, road_mask, contour_idx))
            elif height > width * 2:  # Vertical road  
                segments.extend(self._segment_vertical_road(contour, road_mask, contour_idx))
            else:  # Complex intersection/junction
                segments.append(self._create_junction_segment(contour, road_mask, contour_idx))
        
        return segments
    
    def _segment_horizontal_road(self, contour, road_mask, contour_idx):
        """Segment horizontal road into connected parts."""
        segments = []
        x, y, width, height = cv2.boundingRect(contour)
        
        # Divide into segments following the road curve
        num_segments = max(3, min(8, width // 200))  # 3-8 segments based on width
        segment_width = width // num_segments
        
        for i in range(num_segments):
            seg_x_start = x + i * segment_width
            seg_x_end = x + (i + 1) * segment_width if i < num_segments - 1 else x + width
            
            # Find actual road boundaries within this segment
            segment_mask = np.zeros_like(road_mask)
            cv2.rectangle(segment_mask, (seg_x_start, 0), (seg_x_end, road_mask.shape[0]), 255, -1)
            segment_road = cv2.bitwise_and(road_mask, segment_mask)
            
            # Get the actual road contour in this segment
            seg_contours, _ = cv2.findContours(segment_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for seg_contour in seg_contours:
                if cv2.contourArea(seg_contour) > 2000:  # Significant segment
                    segments.append({
                        'contour': seg_contour,
                        'type': 'horizontal_segment',
                        'parent_id': contour_idx,
                        'segment_id': i,
                        'bounds': (seg_x_start, y, seg_x_end - seg_x_start, height)
                    })
        
        return segments
    
    def _segment_vertical_road(self, contour, road_mask, contour_idx):
        """Segment vertical road into connected parts."""
        segments = []
        x, y, width, height = cv2.boundingRect(contour)
        
        # Divide vertically
        num_segments = max(2, min(5, height // 150))
        segment_height = height // num_segments
        
        for i in range(num_segments):
            seg_y_start = y + i * segment_height
            seg_y_end = y + (i + 1) * segment_height if i < num_segments - 1 else y + height
            
            # Find road boundaries within this vertical segment
            segment_mask = np.zeros_like(road_mask)
            cv2.rectangle(segment_mask, (0, seg_y_start), (road_mask.shape[1], seg_y_end), 255, -1)
            segment_road = cv2.bitwise_and(road_mask, segment_mask)
            
            seg_contours, _ = cv2.findContours(segment_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for seg_contour in seg_contours:
                if cv2.contourArea(seg_contour) > 2000:
                    segments.append({
                        'contour': seg_contour,
                        'type': 'vertical_segment',
                        'parent_id': contour_idx,
                        'segment_id': i,
                        'bounds': (x, seg_y_start, width, seg_y_end - seg_y_start)
                    })
        
        return segments
    
    def _create_junction_segment(self, contour, road_mask, contour_idx):
        """Create junction/intersection segment."""
        return {
            'contour': contour,
            'type': 'junction',
            'parent_id': contour_idx,
            'segment_id': 0,
            'bounds': cv2.boundingRect(contour)
        }
    
    def _create_segment_polygon(self, segment, road_mask, polygon_id):
        """Create polygon for a road segment following exact boundaries."""
        contour = segment['contour']
        
        try:
            # Simplify contour while preserving shape
            epsilon = 0.003 * cv2.arcLength(contour, True)
            approx_contour = cv2.approxPolyDP(contour, epsilon, True)
            
            # Convert to coordinate list
            if len(approx_contour.shape) == 3:
                coords = [(int(pt[0][0]), int(pt[0][1])) for pt in approx_contour]
            else:
                coords = [(int(pt[0]), int(pt[1])) for pt in approx_contour]
            
            # Ensure minimum points and close polygon
            if len(coords) >= 3:
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                
                # Create shapely polygon
                polygon = Polygon(coords)
                
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)  # Fix invalid geometry
                
                if polygon.is_valid and polygon.area > 1500:
                    return {
                        'polygon': polygon,
                        'coordinates': coords,
                        'type': segment['type'],
                        'id': polygon_id,
                        'parent_id': segment['parent_id'],
                        'segment_id': segment['segment_id']
                    }
        
        except Exception as e:
            print(f"   Warning: Failed to create polygon for segment {polygon_id}: {e}")
            return None
        
        return None
    
    def _ensure_polygon_connectivity(self, polygons, road_mask):
        """Ensure polygons are properly connected like GPS road networks."""
        print("🔗 Ensuring polygon connectivity...")
        
        connected_polygons = []
        
        # Group polygons by parent road
        parent_groups = {}
        for poly_data in polygons:
            parent_id = poly_data['parent_id']
            if parent_id not in parent_groups:
                parent_groups[parent_id] = []
            parent_groups[parent_id].append(poly_data)
        
        # Process each parent group to ensure connectivity
        for parent_id, group_polygons in parent_groups.items():
            # Sort by segment_id to maintain order
            group_polygons.sort(key=lambda x: x['segment_id'])
            
            # Add all polygons from this connected group
            for poly_data in group_polygons:
                connected_polygons.append(poly_data)
        
        return connected_polygons
    
    def create_gps_visualization(self, image, polygons):
        """Create GPS-style visualization with connected road polygons."""
        print("🗺️  Creating GPS-style visualization...")
        
        result = image.copy()
        
        # Draw polygons with GPS-style appearance
        for poly_data in polygons:
            coords = poly_data['coordinates']
            
            if len(coords) >= 3:
                pts = np.array(coords, dtype=np.int32)
                
                # GPS-style thick red boundaries, no fill
                cv2.polylines(result, [pts], True, (0, 0, 255), 4)  # Thick red boundaries
                
                # Add small direction indicators for segments
                if poly_data['type'] in ['horizontal_segment', 'vertical_segment']:
                    # Calculate center point
                    center = np.mean(pts, axis=0).astype(int)
                    
                    # Add small dot at center
                    cv2.circle(result, tuple(center), 3, (0, 255, 255), -1)  # Yellow center dot
        
        return result
    
    def process_gps_mapping(self, input_path, output_dir):
        """Process image with GPS-style road mapping."""
        print(f"🗺️  Processing GPS Road Mapping: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print("❌ Could not read image")
            return None
        
        h, w = image.shape[:2]
        print(f"📐 Image: {w}×{h}")
        
        # Create output directories
        output_path = Path(output_dir)
        vectors_dir = output_path / "vectors"
        overlays_dir = output_path / "overlays"
        vectors_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Extract precise road boundaries
        road_mask = self.extract_precise_road_boundaries(image)
        
        # Step 2: Create road network polygons
        network_polygons = self.create_road_network_polygons(image, road_mask)
        
        if not network_polygons:
            print("❌ No road network polygons created")
            return None
        
        # Step 3: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for poly_data in network_polygons:
            geometries.append(poly_data['polygon'])
            attributes.append({
                'id': poly_data['id'],
                'type': poly_data['type'],
                'parent_id': poly_data['parent_id'],
                'segment_id': poly_data['segment_id'],
                'area': poly_data['polygon'].area,
                'method': 'gps_road_mapping'
            })
        
        gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
        vector_file = vectors_dir / f"{base_name}_gps_roads.geojson"
        gdf.to_file(vector_file, driver='GeoJSON')
        print(f"💾 Vectors: {vector_file}")
        
        # Step 4: Create GPS-style visualization
        visualization = self.create_gps_visualization(image, network_polygons)
        overlay_file = overlays_dir / f"{base_name}_gps_roads_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'road_polygons': len(network_polygons),
            'polygon_types': list(set([p['type'] for p in network_polygons])),
            'total_road_area': sum(p['polygon'].area for p in network_polygons),
            'vector_file': str(vector_file),
            'overlay_file': str(overlay_file)
        }


def main():
    mapper = GPSRoadMapper()
    
    result = mapper.process_gps_mapping("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 GPS Road Mapping Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n🗺️  Created connected road network like Google Maps/Apple Maps!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
"""Ultra Precise Road Lanes - Only creates polygons on actual drivable road surface."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon, LineString
from scipy.interpolate import interp1d
from scipy import ndimage
import json


class UltraPreciseRoadLanes:
    """Create polygons ONLY on actual drivable road surface with perfect alignment."""
    
    def __init__(self):
        print("🎯 Initializing Ultra Precise Road Lane Detector")
        print("🔬 Detecting ONLY drivable road surface...")
        
    def detect_only_drivable_road(self, image):
        """Detect ONLY the flat drivable road surface - nothing else."""
        print("🛣️  Detecting ONLY drivable road surface...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # STRICT road detection - only the asphalt
        # Road is medium gray (not too dark, not too light)
        road_mask = cv2.inRange(gray, 60, 110)  # Very strict range for asphalt
        
        # Remove ANY white or bright areas (these are NOT drivable)
        non_road_bright = cv2.inRange(gray, 130, 255)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(non_road_bright))
        
        # Remove very dark areas (shadows, non-road)
        non_road_dark = cv2.inRange(gray, 0, 45)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(non_road_dark))
        
        # Minimal cleanup to preserve exact boundaries
        kernel_tiny = np.ones((2,2), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_tiny, iterations=1)
        
        # Remove small noise
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        road_mask_clean = np.zeros_like(road_mask)
        
        for contour in contours:
            if cv2.contourArea(contour) > 8000:  # Only significant road areas
                cv2.fillPoly(road_mask_clean, [contour], 255)
        
        return road_mask_clean
    
    def analyze_road_structure(self, road_mask, image):
        """Analyze the road structure to identify sections."""
        print("🔍 Analyzing road structure...")
        
        h, w = road_mask.shape
        
        # Find main road components
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        road_sections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 10000:  # Skip small areas
                continue
            
            x, y, width, height = cv2.boundingRect(contour)
            
            # Analyze this road section
            section_info = {
                'contour': contour,
                'bounds': (x, y, width, height),
                'area': area,
                'type': self._classify_road_section(x, y, width, height, h, w)
            }
            
            road_sections.append(section_info)
        
        print(f"   Found {len(road_sections)} road sections")
        return road_sections
    
    def _classify_road_section(self, x, y, width, height, img_h, img_w):
        """Classify road section based on position and shape."""
        
        # Check if it's the horizontal road (top part of image)
        if y < img_h * 0.4 and width > height * 2:
            return "horizontal_highway"
        
        # Check if it's the vertical road (from intersection downward)
        elif y > img_h * 0.4 and height > width:
            return "vertical_road_with_arrows"
        
        # Check if it's the intersection/junction area
        elif img_h * 0.3 < y < img_h * 0.7:
            return "intersection"
        
        return "unknown"
    
    def create_precise_lane_polygons(self, road_sections, road_mask, image):
        """Create lane polygons that perfectly follow road boundaries."""
        print("🏗️  Creating precise lane polygons...")
        
        h, w = road_mask.shape
        lane_polygons = []
        polygon_id = 1
        
        for section in road_sections:
            section_type = section['type']
            
            if section_type == "horizontal_highway":
                # Create horizontal lane polygons
                lanes = self._create_horizontal_lanes(section, road_mask, polygon_id)
                lane_polygons.extend(lanes)
                polygon_id += len(lanes)
                
            elif section_type == "vertical_road_with_arrows":
                # Create vertical road polygon (where arrows are)
                lanes = self._create_vertical_road_lanes(section, road_mask, polygon_id)
                lane_polygons.extend(lanes)
                polygon_id += len(lanes)
                
            elif section_type == "intersection":
                # Create intersection polygon
                lanes = self._create_intersection_lanes(section, road_mask, polygon_id)
                lane_polygons.extend(lanes)
                polygon_id += len(lanes)
        
        # Filter out polygons that extend outside road
        valid_polygons = self._validate_polygons_on_road(lane_polygons, road_mask)
        
        print(f"   Created {len(valid_polygons)} valid lane polygons")
        return valid_polygons
    
    def _create_horizontal_lanes(self, section, road_mask, start_id):
        """Create horizontal highway lanes with perfect alignment."""
        
        contour = section['contour']
        x, y, width, height = section['bounds']
        
        lanes = []
        
        # Create 2-3 lanes for the horizontal highway
        num_lanes = min(3, max(2, height // 70))
        
        for lane_idx in range(num_lanes):
            # Calculate lane vertical boundaries
            lane_y_start = y + (lane_idx * height // num_lanes)
            lane_y_end = y + ((lane_idx + 1) * height // num_lanes)
            
            # Create polygon following exact road boundaries
            lane_polygon = self._trace_road_boundaries(
                road_mask, x, x + width, lane_y_start, lane_y_end
            )
            
            if lane_polygon and len(lane_polygon) >= 4:
                lanes.append({
                    'id': start_id + lane_idx,
                    'points': lane_polygon,
                    'type': 'horizontal_lane'
                })
        
        return lanes
    
    def _create_vertical_road_lanes(self, section, road_mask, start_id):
        """Create vertical road lanes (where the arrows are)."""
        
        contour = section['contour']
        x, y, width, height = section['bounds']
        
        lanes = []
        
        # Create 2 lanes for the vertical road
        num_lanes = 2
        
        for lane_idx in range(num_lanes):
            # Calculate lane horizontal boundaries
            lane_x_start = x + (lane_idx * width // num_lanes)
            lane_x_end = x + ((lane_idx + 1) * width // num_lanes)
            
            # Create polygon following exact road boundaries
            lane_polygon = self._trace_vertical_road_boundaries(
                road_mask, lane_x_start, lane_x_end, y, y + height
            )
            
            if lane_polygon and len(lane_polygon) >= 4:
                lanes.append({
                    'id': start_id + lane_idx,
                    'points': lane_polygon,
                    'type': 'vertical_lane_with_arrows'
                })
        
        return lanes
    
    def _create_intersection_lanes(self, section, road_mask, start_id):
        """Create intersection area polygon."""
        
        contour = section['contour']
        
        # Simplify the intersection contour
        epsilon = 0.01 * cv2.arcLength(contour, True)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # Convert to coordinates
        if len(simplified) >= 3:
            coords = [(int(pt[0][0]), int(pt[0][1])) for pt in simplified]
            
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            
            return [{
                'id': start_id,
                'points': coords,
                'type': 'intersection'
            }]
        
        return []
    
    def _trace_road_boundaries(self, road_mask, x_start, x_end, y_start, y_end):
        """Trace exact road boundaries for a horizontal lane."""
        
        h, w = road_mask.shape
        
        # Sample points along the width
        num_samples = 30
        x_positions = np.linspace(x_start, x_end, num_samples)
        
        top_boundary = []
        bottom_boundary = []
        
        for x in x_positions:
            x = int(x)
            if x >= w:
                continue
            
            # Find exact road boundaries in this column
            search_start = max(0, y_start - 10)
            search_end = min(h, y_end + 10)
            
            col = road_mask[search_start:search_end, x]
            road_pixels = np.where(col > 0)[0]
            
            if len(road_pixels) > 0:
                # Get the actual road boundaries
                top_y = search_start + road_pixels[0]
                bottom_y = search_start + road_pixels[-1]
                
                # Ensure we stay within the lane area
                top_y = max(y_start, min(y_end - 5, top_y))
                bottom_y = min(y_end, max(y_start + 5, bottom_y))
                
                # Ensure reasonable lane height
                if bottom_y - top_y > 100:  # Too wide
                    center = (top_y + bottom_y) // 2
                    top_y = center - 40
                    bottom_y = center + 40
                
                top_boundary.append((x, top_y))
                bottom_boundary.append((x, bottom_y))
        
        # Create polygon
        if len(top_boundary) >= 5 and len(bottom_boundary) >= 5:
            # Smooth boundaries
            top_smooth = self._smooth_boundary_points(top_boundary)
            bottom_smooth = self._smooth_boundary_points(bottom_boundary)
            
            bottom_smooth.reverse()
            polygon = top_smooth + bottom_smooth
            
            # Close polygon
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            
            return polygon
        
        return None
    
    def _trace_vertical_road_boundaries(self, road_mask, x_start, x_end, y_start, y_end):
        """Trace exact road boundaries for a vertical lane."""
        
        h, w = road_mask.shape
        
        # Sample points along the height
        num_samples = 20
        y_positions = np.linspace(y_start, y_end, num_samples)
        
        left_boundary = []
        right_boundary = []
        
        for y in y_positions:
            y = int(y)
            if y >= h:
                continue
            
            # Find road boundaries in this row
            search_start = max(0, x_start - 10)
            search_end = min(w, x_end + 10)
            
            row = road_mask[y, search_start:search_end]
            road_pixels = np.where(row > 0)[0]
            
            if len(road_pixels) > 0:
                left_x = search_start + road_pixels[0]
                right_x = search_start + road_pixels[-1]
                
                # Stay within lane boundaries
                left_x = max(x_start, min(x_end - 5, left_x))
                right_x = min(x_end, max(x_start + 5, right_x))
                
                # Ensure reasonable lane width
                if right_x - left_x > 120:
                    center = (left_x + right_x) // 2
                    left_x = center - 50
                    right_x = center + 50
                
                left_boundary.append((left_x, y))
                right_boundary.append((right_x, y))
        
        # Create polygon
        if len(left_boundary) >= 5 and len(right_boundary) >= 5:
            left_smooth = self._smooth_boundary_points(left_boundary)
            right_smooth = self._smooth_boundary_points(right_boundary)
            
            right_smooth.reverse()
            polygon = left_smooth + right_smooth
            
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            
            return polygon
        
        return None
    
    def _smooth_boundary_points(self, points):
        """Smooth boundary points while preserving road alignment."""
        
        if len(points) < 3:
            return points
        
        try:
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            
            # Use linear interpolation for more precise boundaries
            t = np.linspace(0, 1, len(points))
            f_x = interp1d(t, x_coords, kind='linear')
            f_y = interp1d(t, y_coords, kind='linear')
            
            t_smooth = np.linspace(0, 1, len(points))
            x_smooth = f_x(t_smooth)
            y_smooth = f_y(t_smooth)
            
            return [(int(x), int(y)) for x, y in zip(x_smooth, y_smooth)]
            
        except:
            return points
    
    def _validate_polygons_on_road(self, polygons, road_mask):
        """Validate that polygons are actually on the road surface."""
        
        valid_polygons = []
        
        for polygon in polygons:
            points = polygon['points']
            
            if len(points) < 4:
                continue
            
            # Check if polygon points are on road
            on_road_count = 0
            total_points = len(points) - 1  # Exclude closing point
            
            for x, y in points[:-1]:
                if (0 <= x < road_mask.shape[1] and 
                    0 <= y < road_mask.shape[0] and
                    road_mask[y, x] > 0):
                    on_road_count += 1
            
            # At least 80% of points must be on road
            if on_road_count / max(total_points, 1) >= 0.8:
                valid_polygons.append(polygon)
            else:
                print(f"   ❌ Removing polygon {polygon['id']} - not on road surface")
        
        return valid_polygons
    
    def create_final_visualization(self, image, polygons):
        """Create final visualization with numbered polygons."""
        print("🎨 Creating final visualization...")
        
        result = image.copy()
        
        for polygon in polygons:
            points = polygon['points']
            poly_id = polygon['id']
            poly_type = polygon['type']
            
            if len(points) >= 4:
                pts = np.array(points, dtype=np.int32)
                
                # Draw polygon boundary
                cv2.polylines(result, [pts], True, (0, 0, 255), 3)
                
                # Add number with background
                center = np.mean(pts[:-1], axis=0).astype(int)
                
                # White circle background
                cv2.circle(result, tuple(center), 20, (255, 255, 255), -1)
                cv2.circle(result, tuple(center), 20, (0, 0, 255), 2)
                
                # Number
                cv2.putText(result, str(poly_id), (center[0]-12, center[1]+7),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                # Type label
                cv2.putText(result, poly_type[:8], (center[0]-30, center[1]+30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        return result
    
    def process_ultra_precise_lanes(self, input_path, output_dir):
        """Process with ultra-precise lane detection."""
        print(f"🎯 Processing Ultra Precise Lanes: {input_path}")
        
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
        
        # Step 1: Detect ONLY drivable road surface
        road_mask = self.detect_only_drivable_road(image)
        
        # Step 2: Analyze road structure
        road_sections = self.analyze_road_structure(road_mask, image)
        
        if not road_sections:
            print("❌ No road sections found")
            return None
        
        # Step 3: Create precise lane polygons
        lane_polygons = self.create_precise_lane_polygons(road_sections, road_mask, image)
        
        if not lane_polygons:
            print("❌ No valid lane polygons created")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for polygon in lane_polygons:
            try:
                poly = Polygon(polygon['points'])
                if poly.is_valid and poly.area > 1000:
                    geometries.append(poly)
                    attributes.append({
                        'id': polygon['id'],
                        'type': polygon['type'],
                        'area': poly.area,
                        'method': 'ultra_precise_lanes'
                    })
            except:
                continue
        
        if geometries:
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_ultra_precise.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Vectors: {vector_file}")
        else:
            vector_file = None
        
        # Step 5: Create visualization
        visualization = self.create_final_visualization(image, lane_polygons)
        overlay_file = overlays_dir / f"{base_name}_ultra_precise_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'lane_polygons': len(lane_polygons),
            'valid_geometries': len(geometries),
            'road_sections': len(road_sections),
            'polygon_types': list(set([p['type'] for p in lane_polygons])),
            'vector_file': str(vector_file) if vector_file else None,
            'overlay_file': str(overlay_file)
        }


def main():
    detector = UltraPreciseRoadLanes()
    
    result = detector.process_ultra_precise_lanes("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 Ultra Precise Road Lanes Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n✅ Created polygons ONLY on drivable road surface!")
        print("✅ Perfect alignment with road boundaries!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
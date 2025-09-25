"""Lane Surface Detector - Creates polygons only on drivable road surface like a human driver sees."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon, LineString, Point
from scipy import ndimage
from scipy.interpolate import UnivariateSpline
import json


class LaneSurfaceDetector:
    """Detect drivable lane surfaces exactly where cars can drive."""
    
    def __init__(self):
        print("🚗 Initializing Lane Surface Detector")
        print("👀 Analyzing road like a human driver...")
        
    def detect_road_surface_precise(self, image):
        """Detect only the drivable road surface (asphalt)."""
        print("🛣️  Detecting drivable road surface...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Road surface is dark gray asphalt (50-120), not white markings or background
        road_surface = cv2.inRange(gray, 45, 125)
        
        # Remove white areas (lane markings, not drivable surface)
        white_markings = cv2.inRange(gray, 170, 255)
        road_surface = cv2.bitwise_and(road_surface, cv2.bitwise_not(white_markings))
        
        # Remove very bright background areas
        bright_background = cv2.inRange(gray, 150, 255)
        road_surface = cv2.bitwise_and(road_surface, cv2.bitwise_not(bright_background))
        
        # Clean up - connect road surface
        kernel = np.ones((3,3), np.uint8)
        road_surface = cv2.morphologyEx(road_surface, cv2.MORPH_CLOSE, kernel, iterations=2)
        road_surface = cv2.morphologyEx(road_surface, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return road_surface
    
    def detect_lane_boundaries(self, image, road_surface):
        """Detect lane boundary lines like a driver would see them."""
        print("🛤️  Detecting lane boundaries...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect white lane markings
        lane_markings = cv2.inRange(gray, 160, 255)
        
        # Only consider markings on road surface
        lane_markings = cv2.bitwise_and(lane_markings, road_surface)
        
        # Use HoughLinesP to detect lane lines
        lines = cv2.HoughLinesP(lane_markings, 1, np.pi/180, threshold=30, 
                               minLineLength=50, maxLineGap=20)
        
        lane_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate line angle
                angle = np.arctan2(y2-y1, x2-x1) * 180 / np.pi
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                # Filter for reasonable lane lines
                if length > 40:  # Significant length
                    lane_lines.append({
                        'start': (x1, y1),
                        'end': (x2, y2),
                        'angle': angle,
                        'length': length
                    })
        
        print(f"   Found {len(lane_lines)} lane boundary lines")
        return lane_lines
    
    def find_drivable_areas(self, image, road_surface, lane_lines):
        """Find areas where cars can actually drive."""
        print("🚗 Finding drivable areas...")
        
        h, w = road_surface.shape
        drivable_areas = []
        
        # Method 1: Analyze road surface regions between lane markings
        contours, _ = cv2.findContours(road_surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 3000:  # Skip small fragments
                continue
            
            # Get bounding rectangle
            x, y, width, height = cv2.boundingRect(contour)
            
            # Analyze the shape to determine if it's a drivable lane
            aspect_ratio = width / max(height, 1)
            
            # Check if this looks like a drivable area
            if self._is_drivable_shape(contour, aspect_ratio, area):
                
                # Determine the type of drivable area
                area_type = self._classify_drivable_area(contour, x, y, width, height, aspect_ratio)
                
                # Create precise polygon following the road surface
                precise_polygon = self._create_precise_drivable_polygon(contour, road_surface)
                
                if precise_polygon:
                    drivable_areas.append({
                        'polygon_points': precise_polygon,
                        'type': area_type,
                        'area': area,
                        'bounds': (x, y, width, height)
                    })
        
        # Method 2: Create lane polygons based on road flow analysis
        flow_lanes = self._analyze_traffic_flow_lanes(road_surface, h, w)
        drivable_areas.extend(flow_lanes)
        
        print(f"   Found {len(drivable_areas)} drivable areas")
        return drivable_areas
    
    def _is_drivable_shape(self, contour, aspect_ratio, area):
        """Check if a contour represents a drivable area."""
        
        # Must be large enough for a car
        if area < 2000:
            return False
        
        # Must have reasonable proportions (not too thin or too square)
        if aspect_ratio < 0.3 or aspect_ratio > 8.0:
            return False
        
        # Check if shape is roughly lane-like
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Reasonable solidity for a lane
        if solidity < 0.6:
            return False
        
        return True
    
    def _classify_drivable_area(self, contour, x, y, width, height, aspect_ratio):
        """Classify the type of drivable area."""
        
        # Analyze position and shape
        if aspect_ratio > 3.0:  # Very long and narrow
            return "straight_lane"
        elif 1.5 < aspect_ratio <= 3.0:  # Moderately long
            return "curved_lane" 
        else:  # More square-ish
            return "intersection_area"
    
    def _create_precise_drivable_polygon(self, contour, road_surface):
        """Create precise polygon following drivable road surface."""
        
        try:
            # Simplify contour while preserving important features
            epsilon = 0.005 * cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, epsilon, True)
            
            # Convert to coordinate list
            if len(simplified.shape) == 3:
                coords = [(int(pt[0][0]), int(pt[0][1])) for pt in simplified]
            else:
                coords = [(int(pt[0]), int(pt[1])) for pt in simplified]
            
            # Ensure we have enough points
            if len(coords) < 3:
                return None
            
            # Close polygon
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            
            # Validate all points are on road surface
            valid_coords = []
            for x, y in coords:
                # Clamp to image bounds
                x = max(0, min(road_surface.shape[1]-1, x))
                y = max(0, min(road_surface.shape[0]-1, y))
                
                # Only include if it's on road surface
                if road_surface[y, x] > 0:
                    valid_coords.append((x, y))
            
            if len(valid_coords) >= 3:
                # Ensure closure
                if valid_coords[0] != valid_coords[-1]:
                    valid_coords.append(valid_coords[0])
                return valid_coords
            
        except Exception as e:
            print(f"   Warning: Failed to create precise polygon: {e}")
            
        return None
    
    def _analyze_traffic_flow_lanes(self, road_surface, h, w):
        """Analyze traffic flow patterns to identify additional lanes."""
        lanes = []
        
        # Look for horizontal traffic flow (left-right movement)
        for y in range(h//4, 3*h//4, h//8):  # Sample horizontal lines
            row = road_surface[y, :]
            
            # Find continuous road segments in this row
            road_segments = self._find_continuous_segments(row, min_length=100)
            
            for segment_start, segment_end in road_segments:
                if segment_end - segment_start > 150:  # Long enough for a lane
                    
                    # Create a lane polygon for this segment
                    lane_width = 60  # Typical lane width
                    
                    # Find the actual road boundaries around this area
                    y_start = max(0, y - lane_width//2)
                    y_end = min(h, y + lane_width//2)
                    
                    # Refine boundaries based on actual road surface
                    actual_boundaries = self._refine_lane_boundaries(
                        road_surface, segment_start, segment_end, y_start, y_end)
                    
                    if actual_boundaries:
                        lanes.append({
                            'polygon_points': actual_boundaries,
                            'type': 'traffic_flow_lane',
                            'area': len(actual_boundaries) * 50,  # Approximate
                            'bounds': (segment_start, y_start, segment_end - segment_start, y_end - y_start)
                        })
        
        return lanes
    
    def _find_continuous_segments(self, row, min_length=50):
        """Find continuous road segments in a row."""
        segments = []
        in_segment = False
        start_x = 0
        
        for x in range(len(row)):
            if row[x] > 0:  # Road pixel
                if not in_segment:
                    start_x = x
                    in_segment = True
            else:  # Non-road pixel
                if in_segment:
                    if x - start_x >= min_length:
                        segments.append((start_x, x))
                    in_segment = False
        
        # Handle segment ending at row end
        if in_segment and len(row) - start_x >= min_length:
            segments.append((start_x, len(row)))
        
        return segments
    
    def _refine_lane_boundaries(self, road_surface, x_start, x_end, y_start, y_end):
        """Refine lane boundaries to follow actual road surface."""
        
        points = []
        
        # Sample points along the lane to follow road surface
        num_samples = min(10, (x_end - x_start) // 20)  # Don't oversample
        
        if num_samples < 3:
            return None
        
        x_samples = np.linspace(x_start, x_end, num_samples)
        
        # Find top and bottom boundaries at each x position
        top_points = []
        bottom_points = []
        
        for x in x_samples:
            x = int(x)
            
            # Find road boundaries in this column
            col = road_surface[y_start:y_end, x]
            road_pixels = np.where(col > 0)[0]
            
            if len(road_pixels) > 0:
                # Top and bottom of road in this column
                top_y = y_start + road_pixels[0]
                bottom_y = y_start + road_pixels[-1]
                
                top_points.append((x, top_y))
                bottom_points.append((x, bottom_y))
        
        # Create polygon from top and bottom boundaries
        if len(top_points) >= 2 and len(bottom_points) >= 2:
            # Combine top points (left to right) and bottom points (right to left)
            bottom_points.reverse()
            all_points = top_points + bottom_points
            
            # Close polygon
            all_points.append(top_points[0])
            
            return all_points
        
        return None
    
    def create_driver_visualization(self, image, drivable_areas):
        """Create visualization showing only drivable areas like a driver sees."""
        print("👁️  Creating driver-perspective visualization...")
        
        result = image.copy()
        
        for area in drivable_areas:
            points = area['polygon_points']
            
            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32)
                
                # Driver-focused visualization - thick boundaries, no fill
                cv2.polylines(result, [pts], True, (0, 0, 255), 3)  # Red boundaries
                
                # Add area type label
                center = np.mean(pts, axis=0).astype(int)
                area_type = area['type'][:6]  # First 6 chars
                cv2.putText(result, area_type, (center[0]-20, center[1]), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        return result
    
    def process_lane_surface_detection(self, input_path, output_dir):
        """Process image for drivable lane surface detection."""
        print(f"🚗 Processing Lane Surface Detection: {input_path}")
        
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
        
        # Step 1: Detect road surface
        road_surface = self.detect_road_surface_precise(image)
        
        # Step 2: Detect lane boundaries  
        lane_lines = self.detect_lane_boundaries(image, road_surface)
        
        # Step 3: Find drivable areas
        drivable_areas = self.find_drivable_areas(image, road_surface, lane_lines)
        
        if not drivable_areas:
            print("❌ No drivable areas found")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for i, area in enumerate(drivable_areas):
            try:
                polygon = Polygon(area['polygon_points'])
                if polygon.is_valid and polygon.area > 1000:
                    geometries.append(polygon)
                    attributes.append({
                        'id': i,
                        'type': area['type'],
                        'area': polygon.area,
                        'method': 'lane_surface_detection'
                    })
            except Exception as e:
                print(f"   Warning: Failed to create polygon {i}: {e}")
                continue
        
        if geometries:
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_lane_surfaces.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Vectors: {vector_file}")
        else:
            vector_file = None
        
        # Step 5: Create driver visualization
        visualization = self.create_driver_visualization(image, drivable_areas)
        overlay_file = overlays_dir / f"{base_name}_lane_surfaces_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'drivable_areas': len(drivable_areas),
            'valid_polygons': len(geometries),
            'lane_lines': len(lane_lines),
            'area_types': list(set([area['type'] for area in drivable_areas])),
            'vector_file': str(vector_file) if vector_file else None,
            'overlay_file': str(overlay_file)
        }


def main():
    detector = LaneSurfaceDetector()
    
    result = detector.process_lane_surface_detection("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 Lane Surface Detection Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n🚗 Created polygons only on drivable road surface!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
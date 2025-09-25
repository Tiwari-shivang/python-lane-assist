"""Precision Curved Lanes - Creates curved polygons strictly within road boundaries."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon
from scipy.interpolate import interp1d
from scipy import ndimage
from skimage import morphology, measure
import json


class PrecisionCurvedLanes:
    """Create curved lane polygons that strictly follow road boundaries."""
    
    def __init__(self):
        print("🎯 Initializing Precision Curved Lanes")
        print("📐 Creating curved lanes strictly within road boundaries...")
        
    def extract_road_mask_ultra_precise(self, image):
        """Extract road mask with ultra-precise boundaries."""
        print("🔍 Extracting road mask with ultra precision...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Road surface (asphalt) - very strict range
        road_mask = cv2.inRange(gray, 55, 115)
        
        # Remove white areas (lane markings, signs, etc.)
        white_areas = cv2.inRange(gray, 150, 255)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(white_areas))
        
        # Remove very dark shadows
        dark_shadows = cv2.inRange(gray, 0, 40)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(dark_shadows))
        
        # Clean up with minimal morphology to preserve boundaries
        kernel_small = np.ones((2,2), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_small, iterations=1)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        
        return road_mask
    
    def find_road_segments_with_flow(self, road_mask, image):
        """Find road segments and analyze traffic flow direction."""
        print("🛣️  Finding road segments and analyzing traffic flow...")
        
        h, w = road_mask.shape
        
        # Find road contours
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        road_segments = []
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 5000:  # Skip small fragments
                continue
            
            # Get segment properties
            x, y, width, height = cv2.boundingRect(contour)
            
            # Analyze segment orientation and flow
            segment_info = self._analyze_segment_flow(contour, road_mask, i)
            
            if segment_info:
                road_segments.append(segment_info)
        
        print(f"   Found {len(road_segments)} road segments")
        return road_segments
    
    def _analyze_segment_flow(self, contour, road_mask, segment_id):
        """Analyze traffic flow direction for a road segment."""
        
        # Get bounding rectangle
        x, y, width, height = cv2.boundingRect(contour)
        
        # Create mask for this segment only
        segment_mask = np.zeros_like(road_mask)
        cv2.fillPoly(segment_mask, [contour], 255)
        
        # Determine primary flow direction
        aspect_ratio = width / max(height, 1)
        
        if aspect_ratio > 2.0:  # Horizontal flow
            flow_direction = "horizontal"
        elif height / max(width, 1) > 2.0:  # Vertical flow
            flow_direction = "vertical"
        else:  # Complex intersection
            flow_direction = "intersection"
        
        return {
            'id': segment_id,
            'contour': contour,
            'mask': segment_mask,
            'bounds': (x, y, width, height),
            'flow_direction': flow_direction,
            'area': cv2.contourArea(contour)
        }
    
    def create_precise_curved_lanes(self, road_segments, road_mask):
        """Create precise curved lane polygons for each segment."""
        print("🏗️  Creating precise curved lane polygons...")
        
        all_lane_polygons = []
        polygon_id = 1
        
        for segment in road_segments:
            # Create lane polygons for this segment
            segment_lanes = self._create_lanes_for_segment(segment, road_mask, polygon_id)
            
            all_lane_polygons.extend(segment_lanes)
            polygon_id += len(segment_lanes)
        
        print(f"   Created {len(all_lane_polygons)} precise curved lane polygons")
        return all_lane_polygons
    
    def _create_lanes_for_segment(self, segment, road_mask, start_polygon_id):
        """Create curved lane polygons for a single road segment."""
        
        contour = segment['contour']
        segment_mask = segment['mask']
        flow_direction = segment['flow_direction']
        x, y, width, height = segment['bounds']
        
        lane_polygons = []
        
        if flow_direction == "horizontal":
            # Create horizontal lanes
            lane_polygons = self._create_horizontal_curved_lanes(
                segment_mask, contour, x, y, width, height, start_polygon_id)
                
        elif flow_direction == "vertical":
            # Create vertical lanes
            lane_polygons = self._create_vertical_curved_lanes(
                segment_mask, contour, x, y, width, height, start_polygon_id)
                
        else:  # intersection
            # Create intersection area polygon
            lane_polygons = self._create_intersection_polygon(
                segment_mask, contour, start_polygon_id)
        
        return lane_polygons
    
    def _create_horizontal_curved_lanes(self, segment_mask, contour, x, y, width, height, start_id):
        """Create horizontal curved lanes following road boundaries."""
        
        lanes = []
        
        # Determine number of lanes based on height
        avg_lane_height = 50  # pixels
        num_lanes = max(1, min(5, height // avg_lane_height))
        
        for lane_idx in range(num_lanes):
            # Calculate lane Y boundaries
            lane_y_start = y + (lane_idx * height // num_lanes)
            lane_y_end = y + ((lane_idx + 1) * height // num_lanes)
            
            # Create curved lane polygon
            lane_polygon = self._create_curved_lane_polygon_horizontal(
                segment_mask, x, lane_y_start, width, lane_y_end - lane_y_start)
            
            if lane_polygon and len(lane_polygon) >= 4:
                lanes.append({
                    'id': start_id + lane_idx,
                    'points': lane_polygon,
                    'type': 'horizontal_curved_lane',
                    'lane_index': lane_idx
                })
        
        return lanes
    
    def _create_curved_lane_polygon_horizontal(self, segment_mask, x_start, y_center, width, lane_height):
        """Create a single curved lane polygon following road boundaries horizontally."""
        
        h, w = segment_mask.shape
        
        # Sample points across the width of the segment
        num_samples = min(20, width // 20)  # Don't oversample
        if num_samples < 3:
            return None
        
        x_positions = np.linspace(x_start, x_start + width, num_samples)
        
        top_boundary = []
        bottom_boundary = []
        
        for x_pos in x_positions:
            x = int(x_pos)
            
            if x >= w:
                continue
            
            # Find road boundaries at this x position within lane area
            y_search_start = max(0, int(y_center - lane_height//2))
            y_search_end = min(h, int(y_center + lane_height//2))
            
            # Get column slice
            col = segment_mask[y_search_start:y_search_end, x]
            road_pixels = np.where(col > 0)[0]
            
            if len(road_pixels) > 0:
                # Find top and bottom boundaries
                top_y = y_search_start + road_pixels[0]
                bottom_y = y_search_start + road_pixels[-1]
                
                # Ensure we don't make lanes too wide
                max_lane_height = 80
                if bottom_y - top_y > max_lane_height:
                    center = (top_y + bottom_y) // 2
                    top_y = center - max_lane_height // 2
                    bottom_y = center + max_lane_height // 2
                
                top_boundary.append((x, top_y))
                bottom_boundary.append((x, bottom_y))
        
        # Create smooth polygon
        if len(top_boundary) >= 3 and len(bottom_boundary) >= 3:
            # Smooth the boundaries
            top_smooth = self._smooth_boundary(top_boundary)
            bottom_smooth = self._smooth_boundary(bottom_boundary)
            
            # Create polygon
            bottom_smooth.reverse()  # Reverse for proper winding
            polygon_points = top_smooth + bottom_smooth
            
            # Close polygon
            if len(polygon_points) > 0 and polygon_points[0] != polygon_points[-1]:
                polygon_points.append(polygon_points[0])
            
            return polygon_points
        
        return None
    
    def _create_vertical_curved_lanes(self, segment_mask, contour, x, y, width, height, start_id):
        """Create vertical curved lanes."""
        
        lanes = []
        
        # For vertical lanes, create based on width
        avg_lane_width = 60
        num_lanes = max(1, min(3, width // avg_lane_width))
        
        for lane_idx in range(num_lanes):
            lane_x_start = x + (lane_idx * width // num_lanes)
            lane_x_end = x + ((lane_idx + 1) * width // num_lanes)
            
            # Create vertical curved lane
            lane_polygon = self._create_curved_lane_polygon_vertical(
                segment_mask, lane_x_start, y, lane_x_end - lane_x_start, height)
            
            if lane_polygon and len(lane_polygon) >= 4:
                lanes.append({
                    'id': start_id + lane_idx,
                    'points': lane_polygon,
                    'type': 'vertical_curved_lane',
                    'lane_index': lane_idx
                })
        
        return lanes
    
    def _create_curved_lane_polygon_vertical(self, segment_mask, x_center, y_start, lane_width, height):
        """Create a single curved vertical lane polygon."""
        
        h, w = segment_mask.shape
        
        # Sample points along the height
        num_samples = min(15, height // 15)
        if num_samples < 3:
            return None
        
        y_positions = np.linspace(y_start, y_start + height, num_samples)
        
        left_boundary = []
        right_boundary = []
        
        for y_pos in y_positions:
            y = int(y_pos)
            
            if y >= h:
                continue
            
            # Find road boundaries at this y position
            x_search_start = max(0, int(x_center - lane_width//2))
            x_search_end = min(w, int(x_center + lane_width//2))
            
            # Get row slice
            row = segment_mask[y, x_search_start:x_search_end]
            road_pixels = np.where(row > 0)[0]
            
            if len(road_pixels) > 0:
                left_x = x_search_start + road_pixels[0]
                right_x = x_search_start + road_pixels[-1]
                
                # Limit lane width
                max_lane_width = 100
                if right_x - left_x > max_lane_width:
                    center = (left_x + right_x) // 2
                    left_x = center - max_lane_width // 2
                    right_x = center + max_lane_width // 2
                
                left_boundary.append((left_x, y))
                right_boundary.append((right_x, y))
        
        # Create polygon
        if len(left_boundary) >= 3 and len(right_boundary) >= 3:
            left_smooth = self._smooth_boundary(left_boundary)
            right_smooth = self._smooth_boundary(right_boundary)
            
            right_smooth.reverse()
            polygon_points = left_smooth + right_smooth
            
            if len(polygon_points) > 0 and polygon_points[0] != polygon_points[-1]:
                polygon_points.append(polygon_points[0])
            
            return polygon_points
        
        return None
    
    def _create_intersection_polygon(self, segment_mask, contour, polygon_id):
        """Create polygon for intersection areas."""
        
        # Simplify the contour
        epsilon = 0.01 * cv2.arcLength(contour, True)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # Convert to coordinate list
        if len(simplified.shape) == 3:
            coords = [(int(pt[0][0]), int(pt[0][1])) for pt in simplified]
        else:
            coords = [(int(pt[0]), int(pt[1])) for pt in simplified]
        
        if len(coords) >= 3:
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            
            return [{
                'id': polygon_id,
                'points': coords,
                'type': 'intersection_area',
                'lane_index': 0
            }]
        
        return []
    
    def _smooth_boundary(self, boundary_points):
        """Smooth boundary points using interpolation."""
        if len(boundary_points) < 3:
            return boundary_points
        
        try:
            # Extract x and y coordinates
            x_coords = [pt[0] for pt in boundary_points]
            y_coords = [pt[1] for pt in boundary_points]
            
            # Create parameter array
            t = np.linspace(0, 1, len(x_coords))
            
            # Interpolate
            f_x = interp1d(t, x_coords, kind='quadratic' if len(x_coords) > 2 else 'linear')
            f_y = interp1d(t, y_coords, kind='quadratic' if len(y_coords) > 2 else 'linear')
            
            # Generate smooth points
            t_smooth = np.linspace(0, 1, len(boundary_points))
            x_smooth = f_x(t_smooth)
            y_smooth = f_y(t_smooth)
            
            smooth_points = [(int(x), int(y)) for x, y in zip(x_smooth, y_smooth)]
            return smooth_points
            
        except Exception:
            return boundary_points  # Return original if smoothing fails
    
    def create_numbered_precision_visualization(self, image, lane_polygons):
        """Create visualization with numbered precision polygons."""
        print("🎨 Creating numbered precision visualization...")
        
        result = image.copy()
        
        for polygon_data in lane_polygons:
            points = polygon_data['points']
            polygon_id = polygon_data['id']
            
            if len(points) >= 4:
                pts = np.array(points, dtype=np.int32)
                
                # Draw precise curved boundaries - no fill, thick red lines
                cv2.polylines(result, [pts], True, (0, 0, 255), 3)
                
                # Add numbered label with white background
                if len(pts) > 1:
                    center = np.mean(pts[:-1], axis=0).astype(int)
                    
                    # White circle background
                    cv2.circle(result, tuple(center), 18, (255, 255, 255), -1)
                    cv2.circle(result, tuple(center), 18, (0, 0, 255), 2)
                    
                    # Red number
                    cv2.putText(result, str(polygon_id), (center[0]-10, center[1]+6), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return result
    
    def process_precision_curved_lanes(self, input_path, output_dir):
        """Process image for precision curved lane detection."""
        print(f"🎯 Processing Precision Curved Lanes: {input_path}")
        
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
        
        # Step 1: Extract ultra-precise road mask
        road_mask = self.extract_road_mask_ultra_precise(image)
        
        # Step 2: Find road segments with traffic flow analysis
        road_segments = self.find_road_segments_with_flow(road_mask, image)
        
        if not road_segments:
            print("❌ No road segments found")
            return None
        
        # Step 3: Create precise curved lane polygons
        lane_polygons = self.create_precise_curved_lanes(road_segments, road_mask)
        
        if not lane_polygons:
            print("❌ No lane polygons created")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for polygon_data in lane_polygons:
            try:
                polygon = Polygon(polygon_data['points'])
                if polygon.is_valid and polygon.area > 500:  # Lower threshold
                    geometries.append(polygon)
                    attributes.append({
                        'id': polygon_data['id'],
                        'type': polygon_data['type'],
                        'lane_index': polygon_data['lane_index'],
                        'area': polygon.area,
                        'method': 'precision_curved_lanes'
                    })
            except Exception as e:
                print(f"   Warning: Failed to create polygon {polygon_data.get('id', '?')}: {e}")
                continue
        
        if geometries:
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_precision_curved.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Vectors: {vector_file}")
        else:
            vector_file = None
        
        # Step 5: Create numbered precision visualization
        visualization = self.create_numbered_precision_visualization(image, lane_polygons)
        overlay_file = overlays_dir / f"{base_name}_precision_curved_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'lane_polygons': len(lane_polygons),
            'valid_polygons': len(geometries),
            'road_segments': len(road_segments),
            'polygon_types': list(set([p['type'] for p in lane_polygons])),
            'vector_file': str(vector_file) if vector_file else None,
            'overlay_file': str(overlay_file)
        }


def main():
    detector = PrecisionCurvedLanes()
    
    result = detector.process_precision_curved_lanes("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 Precision Curved Lanes Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n🎯 Created precision curved polygons strictly within road boundaries!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
"""Curved Road Polygon Detector - Creates curved polygons following exact road geometry."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon
from scipy.interpolate import splprep, splev, UnivariateSpline
from scipy import ndimage
from skimage import morphology
import json


class CurvedRoadPolygonDetector:
    """Create curved polygons that follow exact road geometry and curves."""
    
    def __init__(self):
        print("🛣️  Initializing Curved Road Polygon Detector")
        print("📐 Creating curved polygons following road geometry exactly...")
        
    def extract_road_surface_only(self, image):
        """Extract only drivable road surface with high precision."""
        print("🛣️  Extracting road surface with high precision...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Road surface (asphalt) detection - very precise
        road_surface = cv2.inRange(gray, 50, 120)
        
        # Remove white lane markings (not drivable surface)
        white_markings = cv2.inRange(gray, 160, 255)
        road_surface = cv2.bitwise_and(road_surface, cv2.bitwise_not(white_markings))
        
        # Remove bright background areas
        bright_areas = cv2.inRange(gray, 140, 255)
        road_surface = cv2.bitwise_and(road_surface, cv2.bitwise_not(bright_areas))
        
        # Clean and connect road surface
        kernel = np.ones((4,4), np.uint8)
        road_surface = cv2.morphologyEx(road_surface, cv2.MORPH_CLOSE, kernel, iterations=2)
        road_surface = cv2.morphologyEx(road_surface, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
        
        return road_surface
    
    def extract_road_centerlines_and_boundaries(self, road_surface):
        """Extract road centerlines and boundaries for curve following."""
        print("📍 Extracting road centerlines and boundaries...")
        
        # Find road skeleton (centerlines)
        skeleton = morphology.skeletonize(road_surface > 0)
        skeleton_uint8 = (skeleton * 255).astype(np.uint8)
        
        # Find road boundaries using contours
        contours, _ = cv2.findContours(road_surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        road_info = []
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 3000:  # Skip small road fragments
                continue
            
            # Get road properties
            x, y, w, h = cv2.boundingRect(contour)
            
            # Extract centerline points for this road section
            road_mask = np.zeros_like(road_surface)
            cv2.fillPoly(road_mask, [contour], 255)
            
            # Find skeleton points within this road area
            road_skeleton = cv2.bitwise_and(skeleton_uint8, road_mask)
            centerline_points = np.column_stack(np.where(road_skeleton > 0))
            centerline_points = [(pt[1], pt[0]) for pt in centerline_points]  # Convert to (x, y)
            
            if len(centerline_points) > 10:  # Need sufficient points for curve fitting
                road_info.append({
                    'id': i,
                    'contour': contour,
                    'centerline_points': centerline_points,
                    'area': area,
                    'bounds': (x, y, w, h)
                })
        
        print(f"   Found {len(road_info)} road sections with centerlines")
        return road_info
    
    def create_curved_lane_polygons(self, road_info, road_surface):
        """Create curved lane polygons following road geometry exactly."""
        print("🏗️  Creating curved lane polygons...")
        
        curved_polygons = []
        polygon_id = 1
        
        for road_section in road_info:
            contour = road_section['contour']
            centerline_points = road_section['centerline_points']
            
            # Create multiple lane polygons for this road section
            section_polygons = self._create_lanes_for_road_section(
                contour, centerline_points, road_surface, road_section['id'], polygon_id
            )
            
            curved_polygons.extend(section_polygons)
            polygon_id += len(section_polygons)
        
        print(f"   Created {len(curved_polygons)} curved lane polygons")
        return curved_polygons
    
    def _create_lanes_for_road_section(self, contour, centerline_points, road_surface, section_id, start_polygon_id):
        """Create curved lane polygons for a road section."""
        
        if len(centerline_points) < 10:
            return []
        
        # Sort centerline points to form a continuous path
        sorted_points = self._sort_centerline_points(centerline_points)
        
        if len(sorted_points) < 10:
            return []
        
        # Create smooth curve from centerline points
        smooth_centerline = self._create_smooth_curve(sorted_points)
        
        if not smooth_centerline or len(smooth_centerline) < 5:
            return []
        
        # Determine road width at various points
        road_widths = self._calculate_road_widths(smooth_centerline, road_surface)
        
        # Create lane polygons based on road width
        lane_polygons = self._generate_curved_lane_polygons(
            smooth_centerline, road_widths, road_surface, section_id, start_polygon_id
        )
        
        return lane_polygons
    
    def _sort_centerline_points(self, points):
        """Sort centerline points to form a continuous path."""
        if len(points) < 3:
            return points
        
        # Start with the leftmost point
        sorted_points = [min(points, key=lambda p: p[0])]
        remaining_points = [p for p in points if p != sorted_points[0]]
        
        # Build path by always choosing the nearest remaining point
        while remaining_points:
            current = sorted_points[-1]
            nearest = min(remaining_points, key=lambda p: 
                         np.sqrt((p[0] - current[0])**2 + (p[1] - current[1])**2))
            sorted_points.append(nearest)
            remaining_points.remove(nearest)
            
            # Stop if we have enough points and remaining are far away
            if (len(sorted_points) > 20 and remaining_points and
                min(np.sqrt((p[0] - current[0])**2 + (p[1] - current[1])**2) 
                    for p in remaining_points) > 100):
                break
        
        return sorted_points
    
    def _create_smooth_curve(self, points):
        """Create smooth curve from centerline points using spline interpolation."""
        try:
            if len(points) < 4:
                return points
            
            # Convert to numpy arrays
            points_array = np.array(points)
            x = points_array[:, 0]
            y = points_array[:, 1]
            
            # Remove duplicate consecutive points
            unique_indices = [0]
            for i in range(1, len(points)):
                if (abs(x[i] - x[unique_indices[-1]]) > 2 or 
                    abs(y[i] - y[unique_indices[-1]]) > 2):
                    unique_indices.append(i)
            
            if len(unique_indices) < 4:
                return points
            
            x_unique = x[unique_indices]
            y_unique = y[unique_indices]
            
            # Create parameter array
            t = np.linspace(0, 1, len(x_unique))
            
            # Fit splines
            spl_x = UnivariateSpline(t, x_unique, s=0, k=min(3, len(x_unique)-1))
            spl_y = UnivariateSpline(t, y_unique, s=0, k=min(3, len(y_unique)-1))
            
            # Generate smooth curve points
            t_smooth = np.linspace(0, 1, min(50, len(points) * 2))
            x_smooth = spl_x(t_smooth)
            y_smooth = spl_y(t_smooth)
            
            smooth_points = list(zip(x_smooth, y_smooth))
            
            return [(int(x), int(y)) for x, y in smooth_points]
            
        except Exception as e:
            print(f"   Warning: Spline fitting failed: {e}")
            return points[:min(20, len(points))]  # Return subset of original points
    
    def _calculate_road_widths(self, centerline, road_surface):
        """Calculate road width at each point along centerline."""
        widths = []
        
        for i, (cx, cy) in enumerate(centerline):
            # Calculate perpendicular direction at this point
            if i == 0 and i < len(centerline) - 1:
                # Use forward direction
                dx = centerline[i+1][0] - cx
                dy = centerline[i+1][1] - cy
            elif i == len(centerline) - 1:
                # Use backward direction  
                dx = cx - centerline[i-1][0]
                dy = cy - centerline[i-1][1]
            else:
                # Use average of forward and backward
                dx1 = centerline[i+1][0] - cx
                dy1 = centerline[i+1][1] - cy
                dx2 = cx - centerline[i-1][0] 
                dy2 = cy - centerline[i-1][1]
                dx = (dx1 + dx2) / 2
                dy = (dy1 + dy2) / 2
            
            # Perpendicular direction (rotated 90 degrees)
            length = np.sqrt(dx*dx + dy*dy)
            if length > 0:
                perp_x = -dy / length
                perp_y = dx / length
                
                # Find road boundaries in perpendicular direction
                width = self._find_road_width_at_point(cx, cy, perp_x, perp_y, road_surface)
                widths.append(width)
            else:
                widths.append(60)  # Default width
        
        return widths
    
    def _find_road_width_at_point(self, cx, cy, perp_x, perp_y, road_surface):
        """Find road width at a specific point in perpendicular direction."""
        max_search = 100  # Maximum search distance
        
        # Search in both directions perpendicular to centerline
        left_dist = 0
        right_dist = 0
        
        # Search left
        for dist in range(1, max_search):
            x = int(cx + perp_x * dist)
            y = int(cy + perp_y * dist)
            
            if (0 <= x < road_surface.shape[1] and 0 <= y < road_surface.shape[0] and
                road_surface[y, x] > 0):
                left_dist = dist
            else:
                break
        
        # Search right
        for dist in range(1, max_search):
            x = int(cx - perp_x * dist)
            y = int(cy - perp_y * dist)
            
            if (0 <= x < road_surface.shape[1] and 0 <= y < road_surface.shape[0] and
                road_surface[y, x] > 0):
                right_dist = dist
            else:
                break
        
        total_width = left_dist + right_dist
        return max(40, min(150, total_width))  # Clamp to reasonable range
    
    def _generate_curved_lane_polygons(self, centerline, road_widths, road_surface, section_id, start_id):
        """Generate curved lane polygons based on centerline and widths."""
        
        polygons = []
        
        # Determine number of lanes based on average width
        avg_width = np.mean(road_widths)
        num_lanes = max(1, min(4, int(avg_width / 60)))  # 60px per lane
        
        lane_width = avg_width / num_lanes
        
        for lane_idx in range(num_lanes):
            # Calculate offset for this lane
            lane_offset_start = -avg_width/2 + lane_idx * lane_width
            lane_offset_end = lane_offset_start + lane_width
            
            # Create polygon for this lane
            lane_polygon = self._create_single_curved_lane_polygon(
                centerline, road_widths, lane_offset_start, lane_offset_end, road_surface
            )
            
            if lane_polygon and len(lane_polygon) >= 4:
                polygons.append({
                    'id': start_id + lane_idx,
                    'points': lane_polygon,
                    'type': 'curved_lane',
                    'section_id': section_id,
                    'lane_index': lane_idx
                })
        
        return polygons
    
    def _create_single_curved_lane_polygon(self, centerline, widths, offset_start, offset_end, road_surface):
        """Create a single curved lane polygon."""
        
        left_boundary = []
        right_boundary = []
        
        for i, ((cx, cy), width) in enumerate(zip(centerline, widths)):
            # Calculate perpendicular direction
            if i == 0 and i < len(centerline) - 1:
                dx = centerline[i+1][0] - cx
                dy = centerline[i+1][1] - cy
            elif i == len(centerline) - 1:
                dx = cx - centerline[i-1][0]
                dy = cy - centerline[i-1][1]
            else:
                dx = (centerline[i+1][0] - centerline[i-1][0]) / 2
                dy = (centerline[i+1][1] - centerline[i-1][1]) / 2
            
            # Perpendicular unit vector
            length = np.sqrt(dx*dx + dy*dy)
            if length > 0:
                perp_x = -dy / length
                perp_y = dx / length
                
                # Scale offsets by actual road width at this point
                scale = width / np.mean(widths) if np.mean(widths) > 0 else 1
                scaled_offset_start = offset_start * scale
                scaled_offset_end = offset_end * scale
                
                # Calculate lane boundary points
                left_x = int(cx + perp_x * scaled_offset_start)
                left_y = int(cy + perp_y * scaled_offset_start)
                right_x = int(cx + perp_x * scaled_offset_end)
                right_y = int(cy + perp_y * scaled_offset_end)
                
                # Validate points are within road surface
                h, w = road_surface.shape
                if (0 <= left_x < w and 0 <= left_y < h and
                    0 <= right_x < w and 0 <= right_y < h):
                    
                    left_boundary.append((left_x, left_y))
                    right_boundary.append((right_x, right_y))
        
        # Create polygon by combining boundaries
        if len(left_boundary) >= 2 and len(right_boundary) >= 2:
            right_boundary.reverse()  # Reverse for proper polygon order
            polygon_points = left_boundary + right_boundary
            
            # Close polygon
            if polygon_points[0] != polygon_points[-1]:
                polygon_points.append(polygon_points[0])
            
            return polygon_points
        
        return None
    
    def create_numbered_curved_visualization(self, image, curved_polygons):
        """Create visualization with numbered curved polygons."""
        print("🎨 Creating numbered curved visualization...")
        
        result = image.copy()
        
        for polygon_data in curved_polygons:
            points = polygon_data['points']
            polygon_id = polygon_data['id']
            
            if len(points) >= 4:
                pts = np.array(points, dtype=np.int32)
                
                # Draw curved polygon boundaries - thick red lines, no fill
                cv2.polylines(result, [pts], True, (0, 0, 255), 3)
                
                # Add polygon number at center
                center = np.mean(pts[:-1], axis=0).astype(int)  # Exclude closing point
                
                # Draw number with background for visibility
                cv2.circle(result, tuple(center), 15, (255, 255, 255), -1)  # White background
                cv2.putText(result, str(polygon_id), (center[0]-8, center[1]+5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)  # Red number
        
        return result
    
    def process_curved_road_detection(self, input_path, output_dir):
        """Process image for curved road polygon detection."""
        print(f"🛣️  Processing Curved Road Detection: {input_path}")
        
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
        
        # Step 1: Extract road surface only
        road_surface = self.extract_road_surface_only(image)
        
        # Step 2: Extract centerlines and boundaries
        road_info = self.extract_road_centerlines_and_boundaries(road_surface)
        
        if not road_info:
            print("❌ No road sections found")
            return None
        
        # Step 3: Create curved lane polygons
        curved_polygons = self.create_curved_lane_polygons(road_info, road_surface)
        
        if not curved_polygons:
            print("❌ No curved polygons created")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for polygon_data in curved_polygons:
            try:
                polygon = Polygon(polygon_data['points'])
                if polygon.is_valid and polygon.area > 800:
                    geometries.append(polygon)
                    attributes.append({
                        'id': polygon_data['id'],
                        'type': polygon_data['type'],
                        'section_id': polygon_data['section_id'],
                        'lane_index': polygon_data['lane_index'],
                        'area': polygon.area,
                        'method': 'curved_road_detection'
                    })
            except Exception as e:
                print(f"   Warning: Failed to create polygon {polygon_data['id']}: {e}")
                continue
        
        if geometries:
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_curved_roads.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Vectors: {vector_file}")
        else:
            vector_file = None
        
        # Step 5: Create numbered curved visualization
        visualization = self.create_numbered_curved_visualization(image, curved_polygons)
        overlay_file = overlays_dir / f"{base_name}_curved_roads_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'curved_polygons': len(curved_polygons),
            'valid_polygons': len(geometries),
            'road_sections': len(road_info),
            'polygon_types': list(set([p['type'] for p in curved_polygons])),
            'vector_file': str(vector_file) if vector_file else None,
            'overlay_file': str(overlay_file)
        }


def main():
    detector = CurvedRoadPolygonDetector()
    
    result = detector.process_curved_road_detection("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 Curved Road Detection Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n🛣️  Created curved polygons following exact road geometry!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()
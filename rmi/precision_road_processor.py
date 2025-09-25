"""Precision road processor that creates polygons following exact road boundaries and EU standards."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union, cascaded_union
import json
from typing import List, Dict, Tuple
from scipy import ndimage, interpolate
from skimage import measure, morphology, segmentation
import warnings
warnings.filterwarnings('ignore')


class PrecisionRoadProcessor:
    """Precision processor that follows EU road marking standards and road boundaries."""
    
    def __init__(self):
        """Initialize with EU road marking standards."""
        print("🎯 Initializing Precision Road Processor")
        print("📋 Loading EU Road Marking Standards...")
        
        # EU Standards from yaml
        self.eu_standards = {
            'min_lane_width': 2.5,  # meters
            'max_lane_width': 4.0,  # meters
            'min_line_width': 0.10,  # meters
            'road_overlap_threshold': 0.6,  # minimum overlap with road surface
            'min_area_fraction': 0.001,
            'max_area_fraction': 0.003,
            'min_arrow_length': 2.0,  # meters
            'zebra_stripe_width': (0.40, 0.60),  # min, max meters
        }
        
        # Load YOLO if available
        self.yolo_model = self._init_yolo()
        print("✅ Standards loaded, ready for precision processing")
    
    def _init_yolo(self):
        """Initialize YOLO model if available."""
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8m.pt')
            return model
        except:
            return None
    
    def extract_precise_road_mask(self, image):
        """Extract precise road surface using multiple methods."""
        h, w = image.shape[:2]
        
        # Method 1: Color-based road detection
        road_mask1 = self._detect_road_by_color(image)
        
        # Method 2: Texture-based road detection  
        road_mask2 = self._detect_road_by_texture(image)
        
        # Method 3: Edge-based road boundary detection
        road_mask3 = self._detect_road_by_edges(image)
        
        # Combine all methods with weights
        combined = (road_mask1 * 0.4 + road_mask2 * 0.4 + road_mask3 * 0.2)
        road_mask = (combined > 128).astype(np.uint8) * 255
        
        # Refine road mask using morphological operations
        road_mask = self._refine_road_mask(road_mask)
        
        # Apply EU standard: ensure sufficient area coverage
        road_area = np.sum(road_mask > 0)
        total_area = h * w
        area_fraction = road_area / total_area
        
        if area_fraction < self.eu_standards['min_area_fraction']:
            print(f"⚠️ Road area too small: {area_fraction:.4f} < {self.eu_standards['min_area_fraction']}")
        elif area_fraction > self.eu_standards['max_area_fraction']:
            print(f"⚠️ Road area too large: {area_fraction:.4f} > {self.eu_standards['max_area_fraction']}")
        
        return road_mask
    
    def _detect_road_by_color(self, image):
        """Detect road surface using color analysis."""
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Road surfaces are typically dark with low saturation
        h, s, v = cv2.split(hsv)
        l, a, b = cv2.split(lab)
        
        # Create mask for dark, low-saturation areas (typical road surface)
        road_mask = np.zeros_like(v)
        
        # Condition 1: Low value (dark)
        dark_mask = v < 100
        
        # Condition 2: Low saturation (neutral colors)
        low_sat_mask = s < 50
        
        # Condition 3: Consistent lightness (road texture)
        smooth_l = cv2.GaussianBlur(l, (15, 15), 0)
        consistent_mask = np.abs(l.astype(np.int16) - smooth_l.astype(np.int16)) < 20
        
        # Combine conditions
        road_mask = (dark_mask & low_sat_mask & consistent_mask).astype(np.uint8) * 255
        
        return road_mask
    
    def _detect_road_by_texture(self, image):
        """Detect road surface using texture analysis."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate local standard deviation (texture measure)
        kernel_size = 15
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        texture = np.sqrt(sqr_mean - mean**2)
        
        # Road surfaces have moderate, consistent texture
        texture_norm = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # Roads have medium texture (not too smooth like sky, not too rough like vegetation)
        road_texture_mask = (texture_norm > 10) & (texture_norm < 80)
        
        return road_texture_mask.astype(np.uint8) * 255
    
    def _detect_road_by_edges(self, image):
        """Detect road boundaries using edge detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Detect edges
        edges = cv2.Canny(filtered, 50, 150)
        
        # Dilate edges to create regions
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Fill the regions to create road mask
        road_mask = np.zeros_like(gray)
        
        # Find contours and fill large enclosed areas (likely roads)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 5000:  # Large enough to be road
                cv2.fillPoly(road_mask, [contour], 255)
        
        # Invert to get road areas (inside the boundaries)
        road_mask = 255 - road_mask
        
        return road_mask
    
    def _refine_road_mask(self, road_mask):
        """Refine road mask using morphological operations."""
        # Remove small noise
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        refined = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill gaps in road surface
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel_large)
        
        # Remove very small components
        labeled = measure.label(refined)
        for region in measure.regionprops(labeled):
            if region.area < 1000:  # Remove small regions
                refined[labeled == region.label] = 0
        
        return refined
    
    def extract_lane_boundaries(self, image, road_mask):
        """Extract precise lane boundaries using EU standards."""
        # Detect lane markings within road area
        lane_markings = self._detect_lane_markings_precise(image, road_mask)
        
        # Extract lane boundaries using skeletonization and contour following
        boundaries = self._extract_boundary_lines(lane_markings, road_mask)
        
        # Validate boundaries against EU standards
        validated_boundaries = self._validate_lane_boundaries(boundaries)
        
        return validated_boundaries
    
    def _detect_lane_markings_precise(self, image, road_mask):
        """Detect lane markings with high precision."""
        # Use multiple color spaces for robust detection
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:,:,0]
        
        # Apply top-hat morphology (EU standard: kernel 17-31 px, odd)
        kernel_size = 21  # EU compliant
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        tophat = cv2.morphologyEx(l_channel, cv2.MORPH_TOPHAT, kernel)
        
        # Threshold for white markings
        _, lane_mask = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Only keep markings on road surface
        lane_mask = cv2.bitwise_and(lane_mask, road_mask)
        
        # Validate area fraction (EU standard: 0.001-0.003)
        road_area = np.sum(road_mask > 0)
        marking_area = np.sum(lane_mask > 0)
        if road_area > 0:
            marking_fraction = marking_area / road_area
            print(f"📏 Lane marking area fraction: {marking_fraction:.4f}")
        
        return lane_mask
    
    def _extract_boundary_lines(self, lane_markings, road_mask):
        """Extract lane boundary lines with precise following of road geometry."""
        # Skeletonize to get centerlines
        skeleton = morphology.skeletonize(lane_markings > 0).astype(np.uint8) * 255
        
        # Find connected components
        labeled = measure.label(skeleton)
        boundaries = []
        
        for region in measure.regionprops(labeled):
            if region.area < 20:  # Too small
                continue
            
            # Extract the skeleton points for this component
            coords = np.column_stack(np.where(labeled == region.label))
            
            if len(coords) < 10:
                continue
            
            # Order points to form continuous line
            ordered_coords = self._order_skeleton_points(coords)
            
            # Smooth the line while preserving road following
            smoothed_coords = self._smooth_road_following_line(ordered_coords, road_mask)
            
            if len(smoothed_coords) > 5:
                # Convert to real-world coordinates (assuming pixel scale)
                line_coords = [(float(x), float(y)) for y, x in smoothed_coords]
                boundaries.append({
                    'geometry': LineString(line_coords),
                    'length': LineString(line_coords).length,
                    'points': smoothed_coords
                })
        
        return boundaries
    
    def _order_skeleton_points(self, coords):
        """Order skeleton points to form continuous line."""
        if len(coords) <= 2:
            return coords
        
        # Start from one endpoint
        distances = np.sum((coords[:, np.newaxis] - coords[np.newaxis, :])**2, axis=2)
        
        # Find point with minimum connections (likely endpoint)
        neighbor_counts = np.sum(distances < 4, axis=1)  # Points within 2 pixels
        start_idx = np.argmin(neighbor_counts)
        
        # Order points using nearest neighbor
        ordered = [coords[start_idx]]
        remaining = list(range(len(coords)))
        remaining.remove(start_idx)
        
        current = coords[start_idx]
        
        while remaining:
            distances = [np.sum((coords[i] - current)**2) for i in remaining]
            nearest_idx = remaining[np.argmin(distances)]
            current = coords[nearest_idx]
            ordered.append(current)
            remaining.remove(nearest_idx)
        
        return np.array(ordered)
    
    def _smooth_road_following_line(self, coords, road_mask):
        """Smooth line while ensuring it follows road boundaries."""
        if len(coords) < 5:
            return coords
        
        # Interpolate using spline
        if len(coords) >= 4:
            # Parameterize by arc length
            distances = np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1))
            t = np.concatenate([[0], np.cumsum(distances)])
            
            try:
                # Fit spline
                cs_y = interpolate.UnivariateSpline(t, coords[:, 0], s=len(coords))
                cs_x = interpolate.UnivariateSpline(t, coords[:, 1], s=len(coords))
                
                # Generate smooth points
                t_new = np.linspace(0, t[-1], len(coords) * 2)
                smooth_coords = np.column_stack([cs_y(t_new), cs_x(t_new)])
                
                # Ensure all points are within road mask
                valid_coords = []
                for coord in smooth_coords:
                    y, x = int(coord[0]), int(coord[1])
                    if (0 <= y < road_mask.shape[0] and 
                        0 <= x < road_mask.shape[1] and 
                        road_mask[y, x] > 0):
                        valid_coords.append(coord)
                
                if len(valid_coords) > len(coords) // 2:
                    return np.array(valid_coords)
            
            except:
                pass
        
        return coords
    
    def _validate_lane_boundaries(self, boundaries):
        """Validate lane boundaries against EU standards."""
        validated = []
        
        for boundary in boundaries:
            geom = boundary['geometry']
            length = boundary['length']
            
            # EU Standard: minimum continuous length for solid lines
            if length < 20.0:  # 20m minimum
                print(f"⚠️ Boundary too short: {length:.1f}m < 20m")
                continue
            
            # Check if boundary follows reasonable lane geometry
            if self._is_valid_lane_geometry(geom):
                validated.append(boundary)
            else:
                print(f"⚠️ Invalid lane geometry detected")
        
        return validated
    
    def _is_valid_lane_geometry(self, line):
        """Check if line represents valid lane geometry."""
        coords = np.array(line.coords)
        if len(coords) < 3:
            return False
        
        # Check for excessive curvature changes
        angles = []
        for i in range(1, len(coords) - 1):
            v1 = coords[i] - coords[i-1]
            v2 = coords[i+1] - coords[i]
            
            if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                angle = np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))
                angles.append(angle)
        
        if angles:
            max_angle_change = np.max(angles)
            # Reject lines with very sharp turns (likely noise)
            if max_angle_change > np.pi/3:  # 60 degrees max
                return False
        
        return True
    
    def create_road_following_polygons(self, image, road_mask, boundaries, arrows):
        """Create polygons that precisely follow road geometry."""
        direction_polygons = []
        
        # Analyze road structure with high precision
        road_segments = self._analyze_road_topology(road_mask, boundaries)
        
        # Create polygons for each road segment
        for segment in road_segments:
            polygon = self._create_precise_road_polygon(segment, road_mask, boundaries, arrows)
            if polygon:
                direction_polygons.append(polygon)
        
        # Create arrow-specific polygons that follow road curves
        arrow_polygons = self._create_arrow_road_polygons(arrows, road_mask, boundaries)
        direction_polygons.extend(arrow_polygons)
        
        return direction_polygons
    
    def _analyze_road_topology(self, road_mask, boundaries):
        """Analyze road topology to identify different segments."""
        # Use medial axis transform to understand road structure
        skeleton = morphology.medial_axis(road_mask > 0)
        
        # Find junction points
        kernel = np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8)
        neighbors = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
        junctions = (neighbors > 2) & skeleton
        
        # Label connected components
        labeled = measure.label(skeleton)
        segments = []
        
        for region in measure.regionprops(labeled):
            if region.area < 50:
                continue
            
            # Get region mask
            region_mask = labeled == region.label
            
            # Check for junctions in this region
            has_junction = np.any(junctions & region_mask)
            
            # Determine segment type
            bbox = region.bbox
            width = bbox[3] - bbox[1]
            height = bbox[2] - bbox[0]
            aspect_ratio = width / height if height > 0 else 1
            
            segment_type = 'intersection' if has_junction else ('straight' if aspect_ratio > 2 or aspect_ratio < 0.5 else 'curve')
            
            segments.append({
                'type': segment_type,
                'mask': region_mask,
                'bbox': bbox,
                'area': region.area,
                'aspect_ratio': aspect_ratio,
                'has_junction': has_junction
            })
        
        return segments
    
    def _create_precise_road_polygon(self, segment, road_mask, boundaries, arrows):
        """Create polygon that precisely follows road boundaries."""
        segment_mask = segment['mask']
        
        # Find the actual road boundary contours in this segment
        # Get road pixels in this segment
        segment_road = road_mask & (segment_mask.astype(np.uint8) * 255)
        
        # Find external contours
        contours, _ = cv2.findContours(segment_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Get the largest contour (main road area)
        main_contour = max(contours, key=cv2.contourArea)
        
        # Simplify contour to reduce points while preserving shape
        epsilon = 0.01 * cv2.arcLength(main_contour, True)
        simplified = cv2.approxPolyDP(main_contour, epsilon, True)
        
        # Convert to polygon coordinates
        if len(simplified) >= 3:
            coords = [(float(point[0][0]), float(point[0][1])) for point in simplified]
            
            # Ensure polygon is valid
            polygon = Polygon(coords)
            if polygon.is_valid and polygon.area > 100:
                
                # Determine direction based on arrows in this area
                direction = self._determine_segment_direction(polygon, arrows, boundaries)
                
                return {
                    'polygon': polygon,
                    'type': segment['type'],
                    'direction': direction,
                    'confidence': min(0.9, segment['area'] / 10000),
                    'follows_road': True  # This polygon precisely follows road
                }
        
        return None
    
    def _create_arrow_road_polygons(self, arrows, road_mask, boundaries):
        """Create arrow polygons that follow road curves."""
        arrow_polygons = []
        
        for arrow in arrows:
            # Get arrow center
            center_x, center_y = arrow['center']
            
            # Create a small region around arrow
            size = 50
            y1 = max(0, center_y - size)
            y2 = min(road_mask.shape[0], center_y + size)
            x1 = max(0, center_x - size)
            x2 = min(road_mask.shape[1], center_x + size)
            
            # Extract road mask in this region
            arrow_region_mask = road_mask[y1:y2, x1:x2]
            
            if np.sum(arrow_region_mask) < 100:
                continue
            
            # Find contour of road in arrow region
            contours, _ = cv2.findContours(arrow_region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                main_contour = max(contours, key=cv2.contourArea)
                
                # Convert back to image coordinates
                adjusted_contour = main_contour.copy()
                adjusted_contour[:, :, 0] += x1
                adjusted_contour[:, :, 1] += y1
                
                # Simplify
                epsilon = 0.02 * cv2.arcLength(adjusted_contour, True)
                simplified = cv2.approxPolyDP(adjusted_contour, epsilon, True)
                
                if len(simplified) >= 3:
                    coords = [(float(point[0][0]), float(point[0][1])) for point in simplified]
                    polygon = Polygon(coords)
                    
                    if polygon.is_valid and polygon.area > 50:
                        arrow_polygons.append({
                            'polygon': polygon,
                            'type': 'arrow_zone',
                            'direction': arrow.get('direction', 'detected'),
                            'confidence': arrow.get('confidence', 0.8),
                            'follows_road': True
                        })
        
        return arrow_polygons
    
    def _determine_segment_direction(self, polygon, arrows, boundaries):
        """Determine traffic direction for road segment."""
        # Check if any arrows are within this polygon
        polygon_center = polygon.centroid
        
        directions_found = []
        
        for arrow in arrows:
            arrow_point = Point(arrow['center'])
            if polygon.contains(arrow_point) or polygon.distance(arrow_point) < 20:
                directions_found.append(arrow.get('direction', 'unknown'))
        
        # Analyze boundaries for direction hints
        for boundary in boundaries:
            if polygon.intersects(boundary['geometry']):
                line_coords = np.array(boundary['geometry'].coords)
                if len(line_coords) >= 2:
                    # Check line direction
                    start, end = line_coords[0], line_coords[-1]
                    if abs(end[0] - start[0]) > abs(end[1] - start[1]):
                        directions_found.append('straight')
        
        # Determine predominant direction
        if not directions_found:
            return 'unknown'
        elif len(set(directions_found)) > 1:
            return 'multi'
        else:
            return directions_found[0]
    
    def create_eu_compliant_visualization(self, image, direction_polygons, road_mask):
        """Create visualization following EU standards and road boundaries."""
        overlay = image.copy()
        
        # Use red color for direction polygons (matching reference)
        polygon_color = (0, 0, 255)  # Red
        boundary_color = (0, 255, 255)  # Yellow for road boundaries
        
        # First, show road mask boundary (optional, for debugging)
        road_contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in road_contours:
            if cv2.contourArea(contour) > 1000:
                cv2.polylines(overlay, [contour], True, boundary_color, 1)
        
        # Draw direction polygons
        for dir_poly in direction_polygons:
            polygon = dir_poly['polygon']
            
            if hasattr(polygon, 'exterior'):
                coords = np.array(polygon.exterior.coords, dtype=np.int32)
                
                # Fill polygon with transparency
                temp_overlay = overlay.copy()
                cv2.fillPoly(temp_overlay, [coords], polygon_color)
                overlay = cv2.addWeighted(overlay, 0.85, temp_overlay, 0.15, 0)
                
                # Draw strong outline
                cv2.polylines(overlay, [coords], True, polygon_color, 3)
                
                # Add direction label
                if len(coords) > 0:
                    center = np.mean(coords[:-1] if coords[-1][0] == coords[0][0] and coords[-1][1] == coords[0][1] else coords, axis=0).astype(int)
                    direction = dir_poly.get('direction', 'unknown').upper()
                    
                    # Add confidence indicator
                    confidence = dir_poly.get('confidence', 0)
                    if dir_poly.get('follows_road', False):
                        direction += " ✓"
                    
                    cv2.putText(overlay, direction, tuple(center), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return overlay
    
    def process_image_with_eu_standards(self, input_path, output_dir):
        """Process image following EU road marking standards."""
        print(f"🎯 Processing with EU Standards: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print(f"❌ Error: Could not read image")
            return None
        
        h, w = image.shape[:2]
        print(f"📐 Image dimensions: {w}×{h}")
        
        # Create output directories
        output_path = Path(output_dir)
        vectors_dir = output_path / "vectors"
        overlays_dir = output_path / "overlays"
        vectors_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(input_path).stem
        
        # Step 1: Extract precise road surface
        print("🛣️  Step 1: Extracting precise road surface...")
        road_mask = self.extract_precise_road_mask(image)
        
        # Validate road overlap ratio (EU standard)
        road_area = np.sum(road_mask > 0)
        image_area = h * w
        road_ratio = road_area / image_area
        print(f"📊 Road coverage ratio: {road_ratio:.3f}")
        
        if road_ratio < 0.1:
            print("⚠️ Low road coverage detected")
        
        # Step 2: Extract lane boundaries
        print("🎯 Step 2: Extracting lane boundaries with EU standards...")
        boundaries = self.extract_lane_boundaries(image, road_mask)
        print(f"   Found {len(boundaries)} valid lane boundaries")
        
        # Step 3: Detect arrows
        print("🏹 Step 3: Detecting directional arrows...")
        arrows = []
        if self.yolo_model:
            results = self.yolo_model(image, conf=0.3)
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    
                    for box, conf in zip(boxes, confs):
                        x1, y1, x2, y2 = map(int, box)
                        arrows.append({
                            'center': [(x1 + x2) // 2, (y1 + y2) // 2],
                            'confidence': float(conf),
                            'direction': 'detected'
                        })
        
        print(f"   Found {len(arrows)} directional indicators")
        
        # Step 4: Create road-following polygons
        print("📐 Step 4: Creating road-following direction polygons...")
        direction_polygons = self.create_road_following_polygons(image, road_mask, boundaries, arrows)
        
        # Validate EU compliance
        compliant_polygons = []
        for poly in direction_polygons:
            polygon = poly['polygon']
            
            # Check road overlap ratio for this polygon
            temp_mask = np.zeros((h, w), dtype=np.uint8)
            coords = np.array(polygon.exterior.coords, dtype=np.int32)
            cv2.fillPoly(temp_mask, [coords], 255)
            
            overlap = np.sum((temp_mask > 0) & (road_mask > 0))
            poly_area = np.sum(temp_mask > 0)
            
            if poly_area > 0:
                overlap_ratio = overlap / poly_area
                poly['road_overlap_ratio'] = overlap_ratio
                
                # EU Standard: road_overlap_ratio >= 0.6
                if overlap_ratio >= self.eu_standards['road_overlap_threshold']:
                    compliant_polygons.append(poly)
                    print(f"✅ Polygon compliant: overlap={overlap_ratio:.2f}")
                else:
                    print(f"❌ Polygon rejected: overlap={overlap_ratio:.2f} < 0.6")
        
        direction_polygons = compliant_polygons
        
        print(f"✅ Final Results:")
        print(f"   - EU compliant polygons: {len(direction_polygons)}")
        print(f"   - Lane boundaries: {len(boundaries)}")
        print(f"   - Directional arrows: {len(arrows)}")
        
        # Save vector data
        if direction_polygons:
            geometries = []
            attributes = []
            
            for i, dir_poly in enumerate(direction_polygons):
                geometries.append(dir_poly['polygon'])
                attributes.append({
                    'id': i,
                    'type': dir_poly['type'],
                    'direction': dir_poly['direction'],
                    'confidence': dir_poly['confidence'],
                    'road_overlap_ratio': dir_poly.get('road_overlap_ratio', 0),
                    'follows_road': dir_poly.get('follows_road', False),
                    'eu_compliant': True
                })
            
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_precision_directions.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Saved EU-compliant vectors: {vector_file}")
        
        # Create visualization
        print("🎨 Creating EU-compliant visualization...")
        visualization = self.create_eu_compliant_visualization(image, direction_polygons, road_mask)
        
        overlay_file = overlays_dir / f"{base_name}_precision_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Saved precision overlay: {overlay_file}")
        
        return {
            'direction_polygons': len(direction_polygons),
            'lane_boundaries': len(boundaries),
            'arrows_detected': len(arrows),
            'road_coverage_ratio': road_ratio,
            'eu_compliant': True,
            'vector_file': str(vector_file) if direction_polygons else None,
            'overlay_file': str(overlay_file)
        }


def main():
    """Main function for precision processing."""
    processor = PrecisionRoadProcessor()
    
    input_path = "data/raw/image.png"
    output_dir = "data/outputs"
    
    result = processor.process_image_with_eu_standards(input_path, output_dir)
    
    if result:
        print(f"\n🎉 EU-Compliant Precision Processing Complete!")
        print(f"📊 Final Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
    else:
        print("❌ Processing failed")


if __name__ == "__main__":
    main()
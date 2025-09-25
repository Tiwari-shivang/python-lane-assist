"""Advanced processor for road marking detection with arrow polygons (optimized version)."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
import json
from typing import List, Dict, Tuple
from scipy import ndimage
from skimage import measure, morphology, segmentation
import warnings
warnings.filterwarnings('ignore')


class AdvancedRoadProcessor:
    """Advanced processor for road marking detection with directional polygons."""
    
    def __init__(self):
        """Initialize the processor."""
        print("🚀 Initializing Advanced Road Processor")
        
        # Try to load YOLO if available
        self.yolo_model = self._init_yolo()
    
    def _init_yolo(self):
        """Initialize YOLO model if available."""
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8m.pt')  # This will download if not available
            print("✅ YOLO model loaded successfully")
            return model
        except Exception as e:
            print(f"⚠️ YOLO not available: {e}")
            return None
    
    def detect_road_surface(self, image):
        """Detect road surface using advanced image processing."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 15, 25, 25)
        
        # Use adaptive thresholding for road detection
        binary = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 15, 10)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        road_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(road_mask)
        
        for contour in contours:
            if cv2.contourArea(contour) > 5000:  # Only large road areas
                cv2.drawContours(filled_mask, [contour], -1, 255, -1)
        
        return filled_mask
    
    def detect_lane_markings_advanced(self, image, road_mask):
        """Advanced lane marking detection."""
        # Convert to LAB color space for better white detection
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:,:,0]
        
        # Enhance contrast in L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(l_channel)
        
        # Detect bright regions (lane markings)
        bright_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Only keep markings on road surface
        lane_markings = cv2.bitwise_and(bright_thresh, road_mask)
        
        # Morphological operations to clean lane markings
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        lane_markings = cv2.morphologyEx(lane_markings, cv2.MORPH_CLOSE, kernel)
        lane_markings = cv2.morphologyEx(lane_markings, cv2.MORPH_OPEN, kernel)
        
        return lane_markings
    
    def detect_arrows_advanced(self, image, road_mask):
        """Advanced arrow detection using multiple methods."""
        arrows = []
        
        # Method 1: YOLO detection (if available)
        if self.yolo_model:
            arrows.extend(self._detect_arrows_yolo(image))
        
        # Method 2: Template matching and shape analysis
        arrows.extend(self._detect_arrows_shape_analysis(image, road_mask))
        
        # Method 3: Contour analysis for arrow-like shapes
        arrows.extend(self._detect_arrows_contours(image, road_mask))
        
        # Remove duplicates and filter
        arrows = self._filter_duplicate_arrows(arrows)
        
        return arrows
    
    def _detect_arrows_yolo(self, image):
        """Detect arrows using YOLO."""
        arrows = []
        try:
            results = self.yolo_model(image, conf=0.3)
            
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    
                    for box, conf in zip(boxes, confs):
                        x1, y1, x2, y2 = map(int, box)
                        center = [(x1 + x2) // 2, (y1 + y2) // 2]
                        
                        arrows.append({
                            'method': 'yolo',
                            'bbox': [x1, y1, x2, y2],
                            'center': center,
                            'confidence': float(conf),
                            'direction': 'unknown'
                        })
        except Exception as e:
            print(f"YOLO detection failed: {e}")
        
        return arrows
    
    def _detect_arrows_shape_analysis(self, image, road_mask):
        """Detect arrows using shape analysis."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect white markings
        white_mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)[1]
        markings = cv2.bitwise_and(white_mask, road_mask)
        
        # Find contours
        contours, _ = cv2.findContours(markings, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        arrows = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area (arrows are medium-sized)
            if 300 < area < 8000:
                # Analyze shape properties
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
                
                # Arrows typically have 5-9 vertices after approximation
                if 5 <= len(approx) <= 12:
                    # Get bounding rectangle
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    x1, y1 = np.min(box, axis=0).astype(int)
                    x2, y2 = np.max(box, axis=0).astype(int)
                    
                    center = [(x1 + x2) // 2, (y1 + y2) // 2]
                    
                    # Determine direction based on elongation
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = max(width, height) / min(width, height)
                    
                    if aspect_ratio > 1.5:  # Elongated shape
                        direction = 'straight' if width > height else 'turn'
                    else:
                        direction = 'turn'
                    
                    arrows.append({
                        'method': 'shape',
                        'bbox': [x1, y1, x2, y2],
                        'center': center,
                        'confidence': 0.7,
                        'direction': direction,
                        'contour': contour
                    })
        
        return arrows
    
    def _detect_arrows_contours(self, image, road_mask):
        """Detect arrows using advanced contour analysis."""
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:,:,2]
        
        # Enhance value channel
        enhanced = cv2.equalizeHist(v_channel)
        
        # Detect bright areas
        bright_mask = cv2.threshold(enhanced, 200, 255, cv2.THRESH_BINARY)[1]
        markings = cv2.bitwise_and(bright_mask, road_mask)
        
        # Use watershed segmentation to separate connected components
        dist_transform = cv2.distanceTransform(markings, cv2.DIST_L2, 5)
        
        # Find local maxima using simple approach
        kernel = np.ones((21, 21), np.uint8)
        local_max = cv2.dilate(dist_transform, kernel)
        local_maxima = (dist_transform == local_max) & (dist_transform > 10)
        
        markers = measure.label(local_maxima)
        labels = segmentation.watershed(-dist_transform, markers, mask=markings)
        
        arrows = []
        for region_id in np.unique(labels):
            if region_id == 0:  # Skip background
                continue
            
            region_mask = (labels == region_id).astype(np.uint8) * 255
            contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                
                if 200 < area < 6000:
                    # Analyze arrow characteristics
                    moments = cv2.moments(contour)
                    if moments['m00'] > 0:
                        cx = int(moments['m10'] / moments['m00'])
                        cy = int(moments['m01'] / moments['m00'])
                        
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        arrows.append({
                            'method': 'contour',
                            'bbox': [x, y, x+w, y+h],
                            'center': [cx, cy],
                            'confidence': 0.6,
                            'direction': 'detected',
                            'contour': contour
                        })
        
        return arrows
    
    def _filter_duplicate_arrows(self, arrows, distance_threshold=50):
        """Filter duplicate arrow detections."""
        if not arrows:
            return arrows
        
        filtered = []
        for arrow in arrows:
            is_duplicate = False
            cx1, cy1 = arrow['center']
            
            for existing in filtered:
                cx2, cy2 = existing['center']
                distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                
                if distance < distance_threshold:
                    # Keep the one with higher confidence
                    if arrow['confidence'] > existing['confidence']:
                        filtered.remove(existing)
                        filtered.append(arrow)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(arrow)
        
        return filtered
    
    def create_direction_polygons(self, image, arrows, road_mask):
        """Create directional polygons based on detected features."""
        h, w = image.shape[:2]
        direction_polygons = []
        
        # Analyze road structure
        road_regions = self._analyze_road_structure_advanced(road_mask, image)
        
        # Create polygons for each road region
        for region in road_regions:
            polygon = self._create_region_polygon(region, arrows)
            if polygon:
                direction_polygons.append({
                    'polygon': polygon,
                    'type': region['type'],
                    'direction': region.get('direction', 'unknown'),
                    'confidence': region.get('confidence', 0.7)
                })
        
        # Create specific polygons around detected arrows
        for arrow in arrows:
            arrow_polygon = self._create_enhanced_arrow_polygon(arrow, image)
            if arrow_polygon:
                direction_polygons.append({
                    'polygon': arrow_polygon,
                    'type': 'arrow_zone',
                    'direction': arrow['direction'],
                    'confidence': arrow['confidence']
                })
        
        return direction_polygons
    
    def _analyze_road_structure_advanced(self, road_mask, image):
        """Advanced road structure analysis."""
        # Use skeleton analysis to understand road topology
        skeleton = morphology.skeletonize(road_mask > 0)
        
        # Find junction points (pixels with more than 2 neighbors)
        kernel = np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8)
        neighbors = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
        junctions = (neighbors > 2) & skeleton
        
        # Analyze connected components
        labeled = measure.label(road_mask)
        regions = measure.regionprops(labeled, intensity_image=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        
        road_regions = []
        for region in regions:
            if region.area > 8000:  # Significant road areas
                bbox = region.bbox
                centroid = region.centroid
                
                # Determine region type based on shape and junctions
                width = bbox[3] - bbox[1]
                height = bbox[2] - bbox[0]
                aspect_ratio = width / height
                
                # Check for junctions in this region
                region_mask = labeled == region.label
                junction_count = np.sum(junctions & region_mask)
                
                if junction_count > 0:
                    region_type = 'intersection'
                    direction = 'multi'
                elif aspect_ratio > 2:
                    region_type = 'straight_road'
                    direction = 'straight'
                elif aspect_ratio < 0.5:
                    region_type = 'straight_road'
                    direction = 'straight'
                else:
                    region_type = 'turn_area'
                    direction = 'turn'
                
                road_regions.append({
                    'type': region_type,
                    'direction': direction,
                    'bbox': bbox,
                    'centroid': centroid,
                    'area': region.area,
                    'confidence': min(0.9, region.area / 50000)
                })
        
        return road_regions
    
    def _create_region_polygon(self, region, arrows):
        """Create polygon for road region."""
        bbox = region['bbox']
        
        # Create polygon with strategic shape based on region type
        if region['type'] == 'intersection':
            # Create larger polygon for intersections
            padding = 30
        elif region['type'] == 'turn_area':
            # Create curved polygon for turns
            padding = 25
        else:
            # Standard padding for straight roads
            padding = 20
        
        coords = [
            [bbox[1] - padding, bbox[0] - padding],
            [bbox[3] + padding, bbox[0] - padding],
            [bbox[3] + padding, bbox[2] + padding],
            [bbox[1] - padding, bbox[2] + padding],
            [bbox[1] - padding, bbox[0] - padding]
        ]
        
        return Polygon(coords)
    
    def _create_enhanced_arrow_polygon(self, arrow, image):
        """Create enhanced polygon around arrow marking."""
        if 'contour' in arrow:
            # Use the actual contour if available
            contour = arrow['contour']
            # Expand the contour
            hull = cv2.convexHull(contour)
            epsilon = 0.02 * cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, epsilon, True)
            
            # Convert to Shapely polygon
            coords = [(float(point[0][0]), float(point[0][1])) for point in approx]
            if len(coords) >= 3:
                return Polygon(coords)
        
        # Fallback to bounding box
        bbox = arrow['bbox']
        x1, y1, x2, y2 = bbox
        
        # Expand based on arrow direction
        if arrow['direction'] == 'straight':
            # Expand more in the direction of movement
            expand_x = (x2 - x1) * 0.3
            expand_y = (y2 - y1) * 0.2
        else:
            # Standard expansion for turns
            expand_x = expand_y = 15
        
        coords = [
            [x1 - expand_x, y1 - expand_y],
            [x2 + expand_x, y1 - expand_y],
            [x2 + expand_x, y2 + expand_y],
            [x1 - expand_x, y2 + expand_y],
            [x1 - expand_x, y1 - expand_y]
        ]
        
        return Polygon(coords)
    
    def create_professional_visualization(self, image, direction_polygons, arrows):
        """Create professional visualization like the reference image."""
        overlay = image.copy()
        
        # Use red color for direction polygons (matching reference)
        polygon_color = (0, 0, 255)  # Red in BGR
        arrow_color = (0, 255, 0)    # Green for arrow centers
        
        # Draw direction polygons
        for dir_poly in direction_polygons:
            polygon = dir_poly['polygon']
            
            # Convert to OpenCV format
            if hasattr(polygon, 'exterior'):
                coords = np.array(polygon.exterior.coords, dtype=np.int32)
                
                # Draw filled polygon with transparency
                temp_overlay = overlay.copy()
                cv2.fillPoly(temp_overlay, [coords], polygon_color)
                overlay = cv2.addWeighted(overlay, 0.85, temp_overlay, 0.15, 0)
                
                # Draw strong outline
                cv2.polylines(overlay, [coords], True, polygon_color, 4)
                
                # Add direction label
                if len(coords) > 0:
                    center = np.mean(coords[:-1], axis=0).astype(int)
                    direction = dir_poly.get('direction', 'unknown')
                    cv2.putText(overlay, direction.upper(), tuple(center), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw arrow detection points
        for arrow in arrows:
            center = tuple(map(int, arrow['center']))
            cv2.circle(overlay, center, 8, arrow_color, -1)
            cv2.circle(overlay, center, 12, (255, 255, 255), 2)
        
        return overlay
    
    def process_image(self, input_path, output_dir):
        """Process image with advanced ML techniques."""
        print(f"🔥 Processing with Advanced ML Pipeline: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print(f"❌ Error: Could not read image {input_path}")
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
        
        # Processing pipeline
        print("🛣️  Step 1: Detecting road surface...")
        road_mask = self.detect_road_surface(image)
        
        print("🎯 Step 2: Detecting lane markings...")
        lane_markings = self.detect_lane_markings_advanced(image, road_mask)
        
        print("🏹 Step 3: Detecting arrows with multiple methods...")
        arrows = self.detect_arrows_advanced(image, road_mask)
        
        print("📐 Step 4: Creating directional polygons...")
        direction_polygons = self.create_direction_polygons(image, arrows, road_mask)
        
        print(f"✅ Detection Results:")
        print(f"   - Arrows detected: {len(arrows)}")
        print(f"   - Direction polygons: {len(direction_polygons)}")
        
        # Create and save vector data
        if direction_polygons:
            geometries = []
            attributes = []
            
            for i, dir_poly in enumerate(direction_polygons):
                geometries.append(dir_poly['polygon'])
                attributes.append({
                    'id': i,
                    'type': dir_poly['type'],
                    'direction': dir_poly['direction'],
                    'confidence': dir_poly['confidence']
                })
            
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_advanced_directions.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Saved vectors: {vector_file}")
        
        # Create professional visualization
        print("🎨 Creating professional visualization...")
        visualization = self.create_professional_visualization(image, direction_polygons, arrows)
        
        overlay_file = overlays_dir / f"{base_name}_advanced_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Saved visualization: {overlay_file}")
        
        return {
            'arrows_detected': len(arrows),
            'direction_polygons': len(direction_polygons),
            'vector_file': str(vector_file) if direction_polygons else None,
            'overlay_file': str(overlay_file)
        }


def main():
    """Main function."""
    processor = AdvancedRoadProcessor()
    
    input_path = "data/raw/image.png"
    output_dir = "data/outputs"
    
    result = processor.process_image(input_path, output_dir)
    
    if result:
        print(f"\n🎉 Advanced Processing Complete!")
        print(f"📊 Final Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
    else:
        print("❌ Processing failed")


if __name__ == "__main__":
    main()
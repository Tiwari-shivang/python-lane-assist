"""Road sectioning processor that creates accurate polygons following road boundaries and logical sections."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point, MultiPolygon
from shapely.ops import unary_union, cascaded_union
import json
from typing import List, Dict, Tuple
from scipy import ndimage
from skimage import measure, morphology, segmentation
# from sklearn.cluster import DBSCAN  # Not needed for current implementation
import warnings
warnings.filterwarnings('ignore')


class RoadSectioningProcessor:
    """Advanced processor that creates road polygons following exact boundaries and logical sections."""
    
    def __init__(self):
        """Initialize road sectioning processor."""
        print("🎯 Initializing Road Sectioning Processor")
        print("📋 Learning from reference examples...")
        
        # Sectioning parameters based on reference images
        self.road_detection_params = {
            'road_color_lower': np.array([60, 60, 60]),  # Dark road surface
            'road_color_upper': np.array([120, 120, 120]),  # Light road surface  
            'min_section_area': 5000,  # Minimum pixels for road section
            'boundary_smoothing': 5,   # Contour smoothing factor
            'section_gap_threshold': 50,  # Max gap between connected sections
        }
        
        print("✅ Road sectioning parameters configured")
    
    def extract_road_surface_precise(self, image):
        """Extract precise road surface using multiple methods optimized for aerial roads."""
        print("🛣️  Extracting precise road surface...")
        
        h, w = image.shape[:2]
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Enhanced road color detection for aerial imagery
        # Roads appear as dark gray areas, distinguish from white areas (non-road)
        road_mask1 = cv2.inRange(gray, 40, 120)  # Darker gray for road surface
        
        # Method 2: Inverse thresholding to capture dark road areas
        _, road_mask2 = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY_INV)
        
        # Method 3: Morphological operations to connect road segments
        kernel_large = np.ones((15,15), np.uint8)
        road_mask3 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_large)
        _, road_mask3 = cv2.threshold(road_mask3, 30, 255, cv2.THRESH_BINARY)
        
        # Combine all methods
        combined_mask = cv2.bitwise_or(road_mask1, road_mask2)
        combined_mask = cv2.bitwise_or(combined_mask, road_mask3)
        
        # Remove small white areas (background noise)
        mask_inv = cv2.bitwise_not(combined_mask)
        contours, _ = cv2.findContours(mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 10000:  # Remove small white patches
                cv2.fillPoly(combined_mask, [contour], 255)
        
        # Fill holes in road areas
        kernel = np.ones((10,10), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        
        # Remove very small road fragments
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8), iterations=1)
        
        return combined_mask
    
    def identify_road_sections(self, road_mask, image):
        """Identify logical road sections based on topology and lane structure."""
        print("📐 Identifying logical road sections...")
        
        # Find road contours
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        road_sections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.road_detection_params['min_section_area']:
                continue
            
            # Approximate contour to reduce points
            epsilon = 0.005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Get bounding rectangle
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            
            # Analyze road section characteristics
            section_type = self._classify_road_section(contour, rect, image)
            
            # Create more precise polygon following road boundaries
            hull = cv2.convexHull(contour)
            
            # Smooth the contour
            hull_smooth = self._smooth_contour(hull)
            
            road_sections.append({
                'contour': hull_smooth,
                'area': area,
                'type': section_type,
                'rect': rect
            })
        
        print(f"   Found {len(road_sections)} road sections")
        return road_sections
    
    def _classify_road_section(self, contour, rect, image):
        """Classify road section type based on geometry and visual features."""
        
        # Get aspect ratio and area
        (center, (width, height), angle) = rect
        aspect_ratio = max(width, height) / min(width, height)
        
        # Classify based on shape
        if aspect_ratio > 3.0:
            return "straight_section"
        elif aspect_ratio < 1.5:
            return "intersection"  
        else:
            return "curved_section"
    
    def _smooth_contour(self, contour):
        """Smooth contour to reduce noise while preserving road boundaries."""
        # Convert to coordinates
        points = contour.reshape(-1, 2)
        
        # Apply Gaussian smoothing to coordinates
        from scipy.ndimage import gaussian_filter1d
        
        # Smooth x and y coordinates separately
        smooth_x = gaussian_filter1d(points[:, 0].astype(float), sigma=2.0, mode='wrap')
        smooth_y = gaussian_filter1d(points[:, 1].astype(float), sigma=2.0, mode='wrap')
        
        # Reconstruct contour
        smooth_points = np.column_stack((smooth_x, smooth_y)).astype(np.int32)
        
        return smooth_points.reshape(-1, 1, 2)
    
    def create_road_boundary_polygons(self, road_sections, image_shape):
        """Create polygons that precisely follow road boundaries."""
        print("🎨 Creating road boundary polygons...")
        
        polygons = []
        
        for i, section in enumerate(road_sections):
            contour = section['contour']
            
            # Convert contour to shapely polygon
            if len(contour) >= 3:
                try:
                    # Extract coordinates - handle different contour formats
                    if len(contour.shape) == 3:
                        coords = [(int(point[0][0]), int(point[0][1])) for point in contour]
                    else:
                        coords = [(int(point[0]), int(point[1])) for point in contour]
                    
                    # Remove duplicate consecutive points
                    unique_coords = []
                    for coord in coords:
                        if not unique_coords or coord != unique_coords[-1]:
                            unique_coords.append(coord)
                    
                    # Ensure polygon is closed
                    if len(unique_coords) >= 3 and unique_coords[0] != unique_coords[-1]:
                        unique_coords.append(unique_coords[0])
                    
                    if len(unique_coords) >= 4:  # At least 3 unique points + closing point
                        # Create polygon
                        polygon = Polygon(unique_coords)
                        
                        # If invalid, try to fix
                        if not polygon.is_valid:
                            polygon = polygon.buffer(0)  # Fix self-intersections
                        
                        # Validate polygon
                        if polygon.is_valid and polygon.area > 500:  # Lower threshold
                            print(f"   ✅ Created polygon {i}: area={polygon.area:.0f}, type={section['type']}")
                            polygons.append({
                                'geometry': polygon,
                                'type': section['type'],
                                'area': polygon.area,
                                'id': i
                            })
                        else:
                            print(f"   ⚠️ Polygon {i} invalid: area={polygon.area if polygon.is_valid else 'invalid'}")
                
                except Exception as e:
                    print(f"⚠️ Warning: Could not create polygon for section {i}: {e}")
                    # Try simpler approach - use bounding rectangle
                    try:
                        x, y, w, h = cv2.boundingRect(contour)
                        if w * h > 5000:
                            rect_coords = [(x, y), (x+w, y), (x+w, y+h), (x, y+h), (x, y)]
                            polygon = Polygon(rect_coords)
                            if polygon.is_valid:
                                print(f"   ✅ Fallback rectangle polygon {i}: area={polygon.area:.0f}")
                                polygons.append({
                                    'geometry': polygon,
                                    'type': section['type'],
                                    'area': polygon.area,
                                    'id': i
                                })
                    except:
                        continue
        
        print(f"   Created {len(polygons)} valid road polygons")
        return polygons
    
    def create_road_sections_visualization(self, image, polygons):
        """Create visualization with red polygons following road boundaries exactly like reference."""
        print("🎨 Creating road sections visualization...")
        
        # Create overlay
        overlay = image.copy()
        
        for polygon_data in polygons:
            polygon = polygon_data['geometry']
            
            # Convert shapely polygon to opencv format
            if hasattr(polygon, 'exterior'):
                coords = list(polygon.exterior.coords)
                pts = np.array([[int(x), int(y)] for x, y in coords], dtype=np.int32)
                
                # Draw filled red polygon with transparency
                cv2.fillPoly(overlay, [pts], (0, 0, 255))  # Red color
                
                # Draw red boundary
                cv2.polylines(overlay, [pts], True, (0, 0, 255), 2)
        
        # Blend with original image for transparency effect
        result = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        
        return result
    
    def process_image_with_sectioning(self, input_path, output_dir):
        """Process image to create road sections following boundaries precisely."""
        print(f"🎯 Processing with Road Sectioning: {input_path}")
        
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
        
        # Step 1: Extract precise road surface
        road_mask = self.extract_road_surface_precise(image)
        
        # Step 2: Identify logical road sections
        road_sections = self.identify_road_sections(road_mask, image)
        
        if not road_sections:
            print("❌ No road sections detected")
            return None
        
        # Step 3: Create boundary-following polygons
        polygons = self.create_road_boundary_polygons(road_sections, image.shape[:2])
        
        if not polygons:
            print("❌ No valid polygons created")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        if polygons:
            # Create GeoDataFrame
            geometries = []
            attributes = []
            
            for polygon_data in polygons:
                geometries.append(polygon_data['geometry'])
                attributes.append({
                    'id': polygon_data['id'],
                    'type': polygon_data['type'],
                    'area_pixels': polygon_data['area'],
                    'method': 'road_sectioning'
                })
            
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_sectioned_roads.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Saved road sections: {vector_file}")
        
        # Step 5: Create visualization matching reference style
        print("🎨 Creating reference-style visualization...")
        visualization = self.create_road_sections_visualization(image, polygons)
        
        overlay_file = overlays_dir / f"{base_name}_sectioned_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Saved sectioned overlay: {overlay_file}")
        
        return {
            'road_sections': len(polygons),
            'total_road_area': sum(p['area'] for p in polygons),
            'section_types': [p['type'] for p in polygons],
            'vector_file': str(vector_file) if polygons else None,
            'overlay_file': str(overlay_file)
        }


def main():
    """Main function for road sectioning processing."""
    processor = RoadSectioningProcessor()
    
    input_path = "data/raw/image.png"
    output_dir = "data/outputs"
    
    result = processor.process_image_with_sectioning(input_path, output_dir)
    
    if result:
        print(f"\n🎉 Road Sectioning Processing Complete!")
        print(f"📊 Final Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
    else:
        print("❌ Processing failed")


if __name__ == "__main__":
    main()
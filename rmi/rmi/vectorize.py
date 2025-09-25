"""Vectorization utilities for converting raster masks to vector geometries."""

import numpy as np
import cv2
from scipy import ndimage
from skimage import morphology, measure
from shapely.geometry import LineString, Polygon, Point, MultiLineString
from shapely.ops import unary_union
import geopandas as gpd
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import RANSACRegressor


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    """
    Extract skeleton from binary mask.
    
    Args:
        mask: Binary mask
        
    Returns:
        skeleton: Skeletonized mask
    """
    skeleton = morphology.skeletonize(mask > 0).astype(np.uint8)
    return skeleton


def extract_centerline(
    mask: np.ndarray,
    simplify_tolerance: float = 2.0
) -> List[LineString]:
    """
    Extract centerlines from lane mask.
    
    Args:
        mask: Binary mask
        simplify_tolerance: Douglas-Peucker tolerance
        
    Returns:
        lines: List of LineString geometries
    """
    skeleton = skeletonize_mask(mask)
    
    lines = []
    visited = np.zeros_like(skeleton, dtype=bool)
    
    h, w = skeleton.shape
    for y in range(h):
        for x in range(w):
            if skeleton[y, x] and not visited[y, x]:
                line_points = trace_line(skeleton, visited, x, y)
                
                if len(line_points) >= 2:
                    line_points = refine_line_points(line_points)
                    
                    line = LineString(line_points)
                    
                    if simplify_tolerance > 0:
                        line = line.simplify(simplify_tolerance, preserve_topology=True)
                    
                    if line.length > 5:
                        lines.append(line)
    
    return lines


def trace_line(
    skeleton: np.ndarray,
    visited: np.ndarray,
    start_x: int,
    start_y: int
) -> List[Tuple[float, float]]:
    """
    Trace connected line points from skeleton.
    
    Args:
        skeleton: Skeleton mask
        visited: Visited pixel tracker
        start_x, start_y: Starting point
        
    Returns:
        points: List of (x, y) coordinates
    """
    points = []
    stack = [(start_x, start_y)]
    
    while stack:
        x, y = stack.pop()
        
        if visited[y, x]:
            continue
        
        visited[y, x] = True
        points.append((x, y))
        
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                
                nx, ny = x + dx, y + dy
                
                if (0 <= nx < skeleton.shape[1] and 
                    0 <= ny < skeleton.shape[0] and
                    skeleton[ny, nx] and not visited[ny, nx]):
                    stack.append((nx, ny))
    
    if len(points) > 1:
        points = order_line_points(points)
    
    return points


def order_line_points(points: List[Tuple[int, int]]) -> List[Tuple[float, float]]:
    """
    Order points to form a continuous line.
    
    Args:
        points: Unordered points
        
    Returns:
        ordered: Ordered points
    """
    if len(points) <= 2:
        return [(float(x), float(y)) for x, y in points]
    
    points = np.array(points)
    
    start_idx = 0
    min_neighbors = float('inf')
    for i, p in enumerate(points):
        distances = np.sqrt(np.sum((points - p)**2, axis=1))
        neighbors = np.sum(distances <= np.sqrt(2))
        if neighbors < min_neighbors:
            min_neighbors = neighbors
            start_idx = i
    
    ordered = [points[start_idx]]
    remaining = list(range(len(points)))
    remaining.remove(start_idx)
    
    while remaining:
        last_point = ordered[-1]
        distances = [np.sqrt(np.sum((points[i] - last_point)**2)) for i in remaining]
        nearest_idx = remaining[np.argmin(distances)]
        ordered.append(points[nearest_idx])
        remaining.remove(nearest_idx)
    
    return [(float(x), float(y)) for x, y in ordered]


def refine_line_points(
    points: List[Tuple[float, float]],
    window_size: int = 5
) -> List[Tuple[float, float]]:
    """
    Refine line points using local fitting.
    
    Args:
        points: Raw line points
        window_size: Smoothing window size
        
    Returns:
        refined: Refined points
    """
    if len(points) < window_size:
        return points
    
    points = np.array(points)
    refined = []
    
    for i in range(len(points)):
        start = max(0, i - window_size // 2)
        end = min(len(points), i + window_size // 2 + 1)
        
        window = points[start:end]
        
        if len(window) >= 3:
            mean_point = np.mean(window, axis=0)
            refined.append((mean_point[0], mean_point[1]))
        else:
            refined.append((points[i][0], points[i][1]))
    
    return refined


def extract_rectangle(mask: np.ndarray) -> Optional[Polygon]:
    """
    Extract minimum area rectangle from mask.
    
    Args:
        mask: Binary mask
        
    Returns:
        rect: Rectangle polygon or None
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    largest_contour = max(contours, key=cv2.contourArea)
    
    if cv2.contourArea(largest_contour) < 100:
        return None
    
    rect = cv2.minAreaRect(largest_contour)
    box = cv2.boxPoints(rect)
    
    return Polygon([(x, y) for x, y in box])


def extract_polygon(
    mask: np.ndarray,
    simplify_tolerance: float = 2.0
) -> List[Polygon]:
    """
    Extract polygons from mask.
    
    Args:
        mask: Binary mask
        simplify_tolerance: Simplification tolerance
        
    Returns:
        polygons: List of polygons
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 50:
            continue
        
        points = [(x[0][0], x[0][1]) for x in contour]
        
        if len(points) >= 3:
            poly = Polygon(points)
            
            if simplify_tolerance > 0:
                poly = poly.simplify(simplify_tolerance, preserve_topology=True)
            
            if poly.is_valid and poly.area > 10:
                polygons.append(poly)
    
    return polygons


def fit_dashed_line(
    skeleton: np.ndarray,
    dash_length: float = 20,
    gap_length: float = 10
) -> List[Dict]:
    """
    Fit dashed line pattern to skeleton.
    
    Args:
        skeleton: Skeleton mask
        dash_length: Expected dash length
        gap_length: Expected gap length
        
    Returns:
        segments: List of dash segments with properties
    """
    lines = extract_centerline(skeleton, simplify_tolerance=0)
    
    segments = []
    for line in lines:
        coords = np.array(line.coords)
        
        if len(coords) < 2:
            continue
        
        distances = np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1))
        cumulative_dist = np.concatenate([[0], np.cumsum(distances)])
        
        total_length = cumulative_dist[-1]
        pattern_length = dash_length + gap_length
        
        current_pos = 0
        is_dash = True
        
        while current_pos < total_length:
            if is_dash:
                end_pos = min(current_pos + dash_length, total_length)
                
                start_idx = np.searchsorted(cumulative_dist, current_pos)
                end_idx = np.searchsorted(cumulative_dist, end_pos)
                
                if end_idx > start_idx:
                    segment_coords = []
                    
                    for i in range(start_idx, min(end_idx + 1, len(coords))):
                        segment_coords.append(coords[i])
                    
                    if len(segment_coords) >= 2:
                        segments.append({
                            'geometry': LineString(segment_coords),
                            'type': 'dash',
                            'length': end_pos - current_pos
                        })
                
                current_pos = end_pos
            else:
                current_pos += gap_length
            
            is_dash = not is_dash
    
    return segments


def detect_stripes(
    mask: np.ndarray,
    min_stripe_width: int = 10,
    max_stripe_width: int = 50
) -> List[Polygon]:
    """
    Detect individual stripes in crosswalk pattern.
    
    Args:
        mask: Crosswalk mask
        min_stripe_width: Minimum stripe width
        max_stripe_width: Maximum stripe width
        
    Returns:
        stripes: List of stripe polygons
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    stripes = []
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        
        if width > height:
            width, height = height, width
        
        if min_stripe_width <= width <= max_stripe_width:
            box = cv2.boxPoints(rect)
            stripe = Polygon([(x, y) for x, y in box])
            stripes.append(stripe)
    
    return stripes


def vectorize_class(
    mask: np.ndarray,
    class_name: str,
    transform: Optional[np.ndarray] = None,
    gsd: float = 1.0
) -> gpd.GeoDataFrame:
    """
    Vectorize mask based on class type.
    
    Args:
        mask: Binary mask
        class_name: Class name
        transform: Optional affine transform
        gsd: Ground sample distance
        
    Returns:
        gdf: GeoDataFrame with vector geometries
    """
    geometries = []
    attributes = []
    
    if 'lane' in class_name and 'center' in class_name:
        lines = extract_centerline(mask, simplify_tolerance=2.0 * gsd)
        
        for line in lines:
            geometries.append(line)
            attributes.append({
                'class': class_name,
                'type': 'dashed' if 'dashed' in class_name else 'solid',
                'width': 0.15 if 'center' in class_name else 0.30,
                'purpose': 'divider'
            })
    
    elif 'lane' in class_name and 'edge' in class_name:
        lines = extract_centerline(mask, simplify_tolerance=3.0 * gsd)
        
        for line in lines:
            geometries.append(line)
            attributes.append({
                'class': class_name,
                'type': 'solid',
                'width': 0.30,
                'purpose': 'boundary'
            })
    
    elif 'stop_bar' in class_name:
        rect = extract_rectangle(mask)
        if rect:
            coords = list(rect.exterior.coords)
            line = LineString([coords[0], coords[1]])
            geometries.append(line)
            attributes.append({
                'class': class_name,
                'type': 'stop_bar',
                'width': 0.60,
                'control': 'stop'
            })
    
    elif 'crosswalk' in class_name:
        polygons = extract_polygon(mask, simplify_tolerance=3.0 * gsd)
        
        for poly in polygons:
            geometries.append(poly)
            attributes.append({
                'class': class_name,
                'type': 'crosswalk',
                'pattern': 'striped'
            })
    
    elif 'hatched' in class_name:
        polygons = extract_polygon(mask, simplify_tolerance=5.0 * gsd)
        
        for poly in polygons:
            geometries.append(poly)
            attributes.append({
                'class': class_name,
                'type': 'hatched',
                'purpose': 'no_drive'
            })
    
    if geometries:
        gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
        
        if transform is not None:
            from .io import pixels_to_map
            from affine import Affine
            
            if isinstance(transform, (list, tuple)):
                transform = Affine(*transform)
            
            def transform_geometry(geom):
                if isinstance(geom, LineString):
                    coords = np.array(geom.coords)
                    transformed = pixels_to_map(coords, transform)
                    return LineString(transformed)
                elif isinstance(geom, Polygon):
                    exterior = np.array(geom.exterior.coords)
                    transformed = pixels_to_map(exterior, transform)
                    return Polygon(transformed)
                return geom
            
            gdf['geometry'] = gdf['geometry'].apply(transform_geometry)
        
        return gdf
    
    return gpd.GeoDataFrame()


def merge_nearby_lines(
    gdf: gpd.GeoDataFrame,
    distance_threshold: float = 5.0,
    angle_threshold: float = 15.0
) -> gpd.GeoDataFrame:
    """
    Merge nearby parallel lines.
    
    Args:
        gdf: GeoDataFrame with line geometries
        distance_threshold: Max distance for merging
        angle_threshold: Max angle difference for merging
        
    Returns:
        merged: GeoDataFrame with merged lines
    """
    if len(gdf) <= 1:
        return gdf
    
    lines = list(gdf.geometry)
    attributes = gdf.drop(columns='geometry').to_dict('records')
    
    merged_indices = set()
    merged_lines = []
    merged_attrs = []
    
    for i in range(len(lines)):
        if i in merged_indices:
            continue
        
        line1 = lines[i]
        merge_candidates = [i]
        
        for j in range(i + 1, len(lines)):
            if j in merged_indices:
                continue
            
            line2 = lines[j]
            
            dist = line1.distance(line2)
            
            if dist < distance_threshold:
                angle1 = compute_line_angle_from_geom(line1)
                angle2 = compute_line_angle_from_geom(line2)
                angle_diff = abs(angle1 - angle2)
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff
                
                if angle_diff < angle_threshold:
                    merge_candidates.append(j)
        
        if len(merge_candidates) > 1:
            multi_line = MultiLineString([lines[idx] for idx in merge_candidates])
            merged_line = unary_union(multi_line)
            
            if isinstance(merged_line, MultiLineString):
                for geom in merged_line.geoms:
                    merged_lines.append(geom)
                    merged_attrs.append(attributes[merge_candidates[0]])
            else:
                merged_lines.append(merged_line)
                merged_attrs.append(attributes[merge_candidates[0]])
            
            merged_indices.update(merge_candidates)
        else:
            merged_lines.append(line1)
            merged_attrs.append(attributes[i])
            merged_indices.add(i)
    
    return gpd.GeoDataFrame(merged_attrs, geometry=merged_lines)


def compute_line_angle_from_geom(line: LineString) -> float:
    """
    Compute overall angle of LineString geometry.
    
    Args:
        line: LineString geometry
        
    Returns:
        angle: Angle in degrees
    """
    coords = np.array(line.coords)
    if len(coords) < 2:
        return 0.0
    
    start = coords[0]
    end = coords[-1]
    
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    
    return np.degrees(np.arctan2(dy, dx)) % 360
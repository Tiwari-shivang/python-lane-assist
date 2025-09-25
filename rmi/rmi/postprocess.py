"""Post-processing utilities for cleaning segmentation masks."""

import numpy as np
import cv2
from scipy import ndimage
from skimage import morphology
from typing import Dict, Tuple, Optional


def remove_small_components(
    mask: np.ndarray,
    min_size: int = 50
) -> np.ndarray:
    """
    Remove small connected components from mask.
    
    Args:
        mask: Binary mask
        min_size: Minimum component size in pixels
        
    Returns:
        cleaned: Mask with small components removed
    """
    labeled, num_features = ndimage.label(mask)
    
    cleaned = np.zeros_like(mask)
    for i in range(1, num_features + 1):
        component = (labeled == i)
        if np.sum(component) >= min_size:
            cleaned[component] = 1
    
    return cleaned.astype(np.uint8)


def fill_holes(
    mask: np.ndarray,
    max_hole_size: int = 100
) -> np.ndarray:
    """
    Fill small holes in mask.
    
    Args:
        mask: Binary mask
        max_hole_size: Maximum hole size to fill
        
    Returns:
        filled: Mask with holes filled
    """
    filled = mask.copy()
    
    h, w = mask.shape
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flood_mask[1:-1, 1:-1] = 1 - mask
    
    cv2.floodFill(flood_mask, None, (0, 0), 2)
    
    holes = (flood_mask[1:-1, 1:-1] == 0).astype(np.uint8)
    
    labeled, num_features = ndimage.label(holes)
    for i in range(1, num_features + 1):
        hole = (labeled == i)
        if np.sum(hole) <= max_hole_size:
            filled[hole] = 1
    
    return filled


def thin_lines(
    mask: np.ndarray,
    max_thickness: int = 15
) -> np.ndarray:
    """
    Thin thick line regions to centerlines.
    
    Args:
        mask: Binary mask
        max_thickness: Maximum allowed thickness
        
    Returns:
        thinned: Thinned mask
    """
    kernel_size = max_thickness
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    skeleton = morphology.skeletonize(opened > 0).astype(np.uint8)
    
    dilation_kernel = np.ones((3, 3), dtype=np.uint8)
    thinned = cv2.dilate(skeleton, dilation_kernel, iterations=2)
    
    return thinned


def connect_broken_lines(
    mask: np.ndarray,
    max_gap: int = 20,
    min_length: int = 30
) -> np.ndarray:
    """
    Connect nearby broken line segments.
    
    Args:
        mask: Binary mask
        max_gap: Maximum gap to bridge
        min_length: Minimum line segment length
        
    Returns:
        connected: Mask with connected lines
    """
    skeleton = morphology.skeletonize(mask > 0).astype(np.uint8)
    
    endpoints = []
    h, w = skeleton.shape
    
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if skeleton[y, x] == 1:
                neighbors = skeleton[y-1:y+2, x-1:x+2].sum() - 1
                if neighbors == 1:
                    endpoints.append((x, y))
    
    connected = mask.copy()
    
    for i, (x1, y1) in enumerate(endpoints):
        for x2, y2 in endpoints[i+1:]:
            dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            if dist <= max_gap and dist > 0:
                angle1 = compute_line_angle(skeleton, x1, y1)
                angle2 = compute_line_angle(skeleton, x2, y2)
                angle_diff = abs(angle1 - angle2)
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff
                
                if angle_diff < 30:
                    cv2.line(connected, (x1, y1), (x2, y2), 1, 2)
    
    return connected


def compute_line_angle(
    skeleton: np.ndarray,
    x: int,
    y: int,
    search_radius: int = 15
) -> float:
    """
    Compute local line angle at a point.
    
    Args:
        skeleton: Skeleton mask
        x, y: Point coordinates
        search_radius: Radius to search for line points
        
    Returns:
        angle: Line angle in degrees
    """
    h, w = skeleton.shape
    y_min = max(0, y - search_radius)
    y_max = min(h, y + search_radius + 1)
    x_min = max(0, x - search_radius)
    x_max = min(w, x + search_radius + 1)
    
    region = skeleton[y_min:y_max, x_min:x_max]
    points = np.column_stack(np.where(region > 0))
    
    if len(points) < 2:
        return 0.0
    
    points[:, 0] += y_min
    points[:, 1] += x_min
    
    if len(points) >= 5:
        vx, vy, _, _ = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
        angle = np.degrees(np.arctan2(vy[0], vx[0]))
    else:
        dy = points[-1, 0] - points[0, 0]
        dx = points[-1, 1] - points[0, 1]
        angle = np.degrees(np.arctan2(dy, dx))
    
    return angle


def clean_crosswalk(
    mask: np.ndarray,
    stripe_width_range: Tuple[int, int] = (10, 50)
) -> np.ndarray:
    """
    Clean crosswalk mask by detecting periodic stripes.
    
    Args:
        mask: Crosswalk mask
        stripe_width_range: Expected stripe width range
        
    Returns:
        cleaned: Cleaned crosswalk mask
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cleaned = np.zeros_like(mask)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue
        
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        width, height = rect[1]
        if width > height:
            width, height = height, width
        
        aspect_ratio = height / width if width > 0 else 0
        
        if aspect_ratio > 2:
            x, y, w, h = cv2.boundingRect(contour)
            roi = mask[y:y+h, x:x+w]
            
            if has_periodic_pattern(roi, stripe_width_range):
                cv2.drawContours(cleaned, [contour], -1, 1, -1)
    
    return cleaned


def has_periodic_pattern(
    roi: np.ndarray,
    width_range: Tuple[int, int]
) -> bool:
    """
    Check if ROI contains periodic stripe pattern.
    
    Args:
        roi: Region of interest
        width_range: Expected stripe width range
        
    Returns:
        has_pattern: Whether periodic pattern exists
    """
    profile = np.mean(roi, axis=0)
    
    profile = profile - np.mean(profile)
    
    if len(profile) < 20:
        return False
    
    autocorr = np.correlate(profile, profile, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    
    min_width, max_width = width_range
    search_range = autocorr[min_width:min(max_width, len(autocorr))]
    
    if len(search_range) > 0:
        peaks = []
        for i in range(1, len(search_range) - 1):
            if search_range[i] > search_range[i-1] and search_range[i] > search_range[i+1]:
                if search_range[i] > np.mean(search_range) + np.std(search_range):
                    peaks.append(i + min_width)
        
        if len(peaks) >= 2:
            periods = np.diff(peaks)
            if np.std(periods) < np.mean(periods) * 0.3:
                return True
    
    return False


def postprocess_class(
    mask: np.ndarray,
    class_name: str,
    params: Optional[Dict] = None
) -> np.ndarray:
    """
    Apply class-specific postprocessing.
    
    Args:
        mask: Raw mask
        class_name: Class name
        params: Optional parameters
        
    Returns:
        processed: Processed mask
    """
    if params is None:
        params = get_default_params()
    
    class_params = params.get(class_name, {})
    
    processed = mask.copy()
    
    if class_params.get('remove_small', True):
        min_size = class_params.get('min_size', 50)
        processed = remove_small_components(processed, min_size)
    
    if class_params.get('fill_holes', False):
        max_hole = class_params.get('max_hole_size', 100)
        processed = fill_holes(processed, max_hole)
    
    if 'lane' in class_name and class_params.get('thin_lines', True):
        max_thickness = class_params.get('max_thickness', 15)
        processed = thin_lines(processed, max_thickness)
    
    if 'lane' in class_name and class_params.get('connect_broken', True):
        max_gap = class_params.get('max_gap', 20)
        processed = connect_broken_lines(processed, max_gap)
    
    if 'crosswalk' in class_name and class_params.get('clean_crosswalk', True):
        processed = clean_crosswalk(processed)
    
    if class_params.get('morphology', None):
        morph_op = class_params['morphology']
        kernel_size = class_params.get('kernel_size', 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if morph_op == 'open':
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        elif morph_op == 'close':
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
    
    return processed


def get_default_params() -> Dict:
    """Get default postprocessing parameters per class."""
    return {
        'lane_center_dashed': {
            'remove_small': True,
            'min_size': 30,
            'thin_lines': True,
            'max_thickness': 12,
            'connect_broken': True,
            'max_gap': 25,
            'morphology': 'open',
            'kernel_size': 3
        },
        'lane_center_solid': {
            'remove_small': True,
            'min_size': 50,
            'thin_lines': True,
            'max_thickness': 15,
            'connect_broken': True,
            'max_gap': 20,
            'fill_holes': True,
            'max_hole_size': 50
        },
        'lane_edge_solid': {
            'remove_small': True,
            'min_size': 100,
            'thin_lines': True,
            'max_thickness': 20,
            'connect_broken': True,
            'max_gap': 30,
            'fill_holes': True,
            'max_hole_size': 100
        },
        'stop_bar': {
            'remove_small': True,
            'min_size': 200,
            'morphology': 'close',
            'kernel_size': 5
        },
        'crosswalk': {
            'remove_small': True,
            'min_size': 500,
            'clean_crosswalk': True,
            'morphology': 'close',
            'kernel_size': 3
        },
        'hatched': {
            'remove_small': True,
            'min_size': 300,
            'fill_holes': True,
            'max_hole_size': 200,
            'morphology': 'close',
            'kernel_size': 5
        }
    }
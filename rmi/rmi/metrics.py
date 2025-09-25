"""Metrics for evaluating road marking detection quality."""

import numpy as np
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union
import geopandas as gpd
from typing import Dict, List, Tuple, Optional


def vector_hit_rate(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    buffer_distance: float = 0.5,
    class_column: str = 'class'
) -> Dict[str, float]:
    """
    Calculate vector hit rate - percentage of GT length covered by predictions.
    
    Args:
        pred_gdf: Predicted vectors
        gt_gdf: Ground truth vectors
        buffer_distance: Buffer distance for matching
        class_column: Column name for class labels
        
    Returns:
        hit_rates: Dict of hit rates per class
    """
    if len(gt_gdf) == 0:
        return {}
    
    hit_rates = {}
    classes = gt_gdf[class_column].unique() if class_column in gt_gdf.columns else ['all']
    
    for cls in classes:
        if class_column in gt_gdf.columns:
            gt_class = gt_gdf[gt_gdf[class_column] == cls]
            pred_class = pred_gdf[pred_gdf[class_column] == cls] if class_column in pred_gdf.columns else pred_gdf
        else:
            gt_class = gt_gdf
            pred_class = pred_gdf
        
        if len(gt_class) == 0:
            continue
        
        total_gt_length = 0
        covered_length = 0
        
        for _, gt_row in gt_class.iterrows():
            gt_geom = gt_row.geometry
            
            if isinstance(gt_geom, LineString):
                gt_length = gt_geom.length
                total_gt_length += gt_length
                
                if len(pred_class) > 0:
                    gt_buffer = gt_geom.buffer(buffer_distance)
                    
                    intersecting_preds = pred_class[pred_class.geometry.intersects(gt_buffer)]
                    
                    if len(intersecting_preds) > 0:
                        pred_union = unary_union(intersecting_preds.geometry.tolist())
                        
                        if hasattr(pred_union, 'buffer'):
                            pred_buffered = pred_union.buffer(buffer_distance)
                            intersection = gt_geom.intersection(pred_buffered)
                            
                            if isinstance(intersection, LineString):
                                covered_length += intersection.length
                            elif hasattr(intersection, 'geoms'):
                                for geom in intersection.geoms:
                                    if isinstance(geom, LineString):
                                        covered_length += geom.length
        
        hit_rate = covered_length / total_gt_length if total_gt_length > 0 else 0
        hit_rates[cls] = hit_rate
    
    overall_hit_rate = np.mean(list(hit_rates.values())) if hit_rates else 0
    hit_rates['overall'] = overall_hit_rate
    
    return hit_rates


def continuity_breaks(
    gdf: gpd.GeoDataFrame,
    max_gap: float = 5.0,
    class_column: str = 'class'
) -> Dict[str, float]:
    """
    Calculate continuity breaks per 100m of road markings.
    
    Args:
        gdf: GeoDataFrame with line geometries
        max_gap: Maximum gap considered as break
        class_column: Column name for class labels
        
    Returns:
        breaks_per_100m: Dict of break rates per class
    """
    if len(gdf) == 0:
        return {}
    
    break_rates = {}
    classes = gdf[class_column].unique() if class_column in gdf.columns else ['all']
    
    for cls in classes:
        if class_column in gdf.columns:
            class_gdf = gdf[gdf[class_column] == cls]
        else:
            class_gdf = gdf
        
        if len(class_gdf) == 0:
            continue
        
        total_length = 0
        total_breaks = 0
        
        lines = list(class_gdf.geometry)
        
        for line in lines:
            if isinstance(line, LineString):
                total_length += line.length
        
        for i, line1 in enumerate(lines):
            if not isinstance(line1, LineString):
                continue
            
            line1_coords = list(line1.coords)
            end_point = Point(line1_coords[-1])
            
            min_distance = float('inf')
            for j, line2 in enumerate(lines):
                if i == j or not isinstance(line2, LineString):
                    continue
                
                line2_coords = list(line2.coords)
                start_point = Point(line2_coords[0])
                
                distance = end_point.distance(start_point)
                min_distance = min(min_distance, distance)
            
            if min_distance > max_gap and min_distance < float('inf'):
                total_breaks += 1
        
        breaks_per_100m = (total_breaks / total_length * 100) if total_length > 0 else 0
        break_rates[cls] = breaks_per_100m
    
    overall_rate = np.mean(list(break_rates.values())) if break_rates else 0
    break_rates['overall'] = overall_rate
    
    return break_rates


def heading_error(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    buffer_distance: float = 2.0,
    class_column: str = 'class'
) -> Dict[str, float]:
    """
    Calculate median heading error between predicted and ground truth lines.
    
    Args:
        pred_gdf: Predicted vectors
        gt_gdf: Ground truth vectors
        buffer_distance: Buffer for matching lines
        class_column: Column name for class labels
        
    Returns:
        heading_errors: Dict of median heading errors per class
    """
    if len(pred_gdf) == 0 or len(gt_gdf) == 0:
        return {}
    
    heading_errors = {}
    classes = gt_gdf[class_column].unique() if class_column in gt_gdf.columns else ['all']
    
    for cls in classes:
        if class_column in gt_gdf.columns:
            gt_class = gt_gdf[gt_gdf[class_column] == cls]
            pred_class = pred_gdf[pred_gdf[class_column] == cls] if class_column in pred_gdf.columns else pred_gdf
        else:
            gt_class = gt_gdf
            pred_class = pred_gdf
        
        if len(gt_class) == 0 or len(pred_class) == 0:
            continue
        
        angle_diffs = []
        
        for _, gt_row in gt_class.iterrows():
            gt_line = gt_row.geometry
            
            if not isinstance(gt_line, LineString):
                continue
            
            gt_angle = compute_line_heading(gt_line)
            gt_buffer = gt_line.buffer(buffer_distance)
            
            best_match_angle_diff = float('inf')
            
            for _, pred_row in pred_class.iterrows():
                pred_line = pred_row.geometry
                
                if not isinstance(pred_line, LineString):
                    continue
                
                if pred_line.intersects(gt_buffer):
                    pred_angle = compute_line_heading(pred_line)
                    
                    angle_diff = abs(gt_angle - pred_angle)
                    if angle_diff > 180:
                        angle_diff = 360 - angle_diff
                    
                    best_match_angle_diff = min(best_match_angle_diff, angle_diff)
            
            if best_match_angle_diff < float('inf'):
                angle_diffs.append(best_match_angle_diff)
        
        median_error = np.median(angle_diffs) if angle_diffs else 0
        heading_errors[cls] = median_error
    
    overall_error = np.mean(list(heading_errors.values())) if heading_errors else 0
    heading_errors['overall'] = overall_error
    
    return heading_errors


def compute_line_heading(line: LineString) -> float:
    """
    Compute overall heading of a LineString.
    
    Args:
        line: LineString geometry
        
    Returns:
        heading: Heading in degrees (0-360)
    """
    coords = list(line.coords)
    if len(coords) < 2:
        return 0.0
    
    start = np.array(coords[0])
    end = np.array(coords[-1])
    
    direction = end - start
    heading = np.degrees(np.arctan2(direction[1], direction[0])) % 360
    
    return heading


def arrow_f1_score(
    pred_arrows: List[Dict],
    gt_arrows: List[Dict],
    distance_threshold: float = 10.0,
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate F1 score for arrow detection.
    
    Args:
        pred_arrows: Predicted arrows
        gt_arrows: Ground truth arrows
        distance_threshold: Max distance for matching
        iou_threshold: IoU threshold for positive match
        
    Returns:
        f1_scores: F1 scores per arrow type
    """
    if not gt_arrows:
        return {}
    
    arrow_types = list(set([arrow.get('type', 'unknown') for arrow in gt_arrows + pred_arrows]))
    f1_scores = {}
    
    for arrow_type in arrow_types:
        gt_type = [a for a in gt_arrows if a.get('type') == arrow_type]
        pred_type = [a for a in pred_arrows if a.get('type') == arrow_type]
        
        if not gt_type:
            continue
        
        tp = 0
        matched_gt = set()
        matched_pred = set()
        
        for i, pred_arrow in enumerate(pred_type):
            pred_center = Point(pred_arrow['center'])
            
            best_match_idx = None
            best_iou = 0
            
            for j, gt_arrow in enumerate(gt_type):
                if j in matched_gt:
                    continue
                
                gt_center = Point(gt_arrow['center'])
                distance = pred_center.distance(gt_center)
                
                if distance <= distance_threshold:
                    if 'mask' in pred_arrow and 'mask' in gt_arrow:
                        iou = compute_mask_iou(pred_arrow['mask'], gt_arrow['mask'])
                        if iou > best_iou and iou >= iou_threshold:
                            best_iou = iou
                            best_match_idx = j
                    else:
                        heading_diff = abs(pred_arrow.get('heading', 0) - gt_arrow.get('heading', 0))
                        if heading_diff > 180:
                            heading_diff = 360 - heading_diff
                        
                        if heading_diff < 45:
                            best_match_idx = j
                            break
            
            if best_match_idx is not None:
                tp += 1
                matched_gt.add(best_match_idx)
                matched_pred.add(i)
        
        fp = len(pred_type) - len(matched_pred)
        fn = len(gt_type) - len(matched_gt)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        f1_scores[arrow_type] = {
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }
    
    if f1_scores:
        overall_f1 = np.mean([scores['f1'] for scores in f1_scores.values()])
        f1_scores['overall'] = {'f1': overall_f1}
    
    return f1_scores


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    Compute IoU between two binary masks.
    
    Args:
        mask1, mask2: Binary masks
        
    Returns:
        iou: Intersection over Union
    """
    if mask1.shape != mask2.shape:
        return 0.0
    
    intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
    union = np.logical_or(mask1 > 0, mask2 > 0).sum()
    
    return intersection / union if union > 0 else 0.0


def comprehensive_evaluation(
    pred_vectors: Dict[str, gpd.GeoDataFrame],
    gt_vectors: Dict[str, gpd.GeoDataFrame],
    pred_arrows: Optional[List[Dict]] = None,
    gt_arrows: Optional[List[Dict]] = None
) -> Dict[str, Dict]:
    """
    Run comprehensive evaluation of all metrics.
    
    Args:
        pred_vectors: Predicted vector layers
        gt_vectors: Ground truth vector layers
        pred_arrows: Predicted arrows
        gt_arrows: Ground truth arrows
        
    Returns:
        results: Complete evaluation results
    """
    results = {}
    
    for layer_name in gt_vectors:
        if layer_name in pred_vectors and len(gt_vectors[layer_name]) > 0:
            layer_results = {}
            
            hit_rates = vector_hit_rate(
                pred_vectors[layer_name],
                gt_vectors[layer_name]
            )
            layer_results['hit_rate'] = hit_rates
            
            breaks = continuity_breaks(pred_vectors[layer_name])
            layer_results['continuity_breaks'] = breaks
            
            if 'lane' in layer_name:
                heading_errors = heading_error(
                    pred_vectors[layer_name],
                    gt_vectors[layer_name]
                )
                layer_results['heading_error'] = heading_errors
            
            results[layer_name] = layer_results
    
    if pred_arrows and gt_arrows:
        arrow_results = arrow_f1_score(pred_arrows, gt_arrows)
        results['arrows'] = arrow_results
    
    return results


def print_evaluation_summary(results: Dict[str, Dict]) -> None:
    """
    Print formatted evaluation summary.
    
    Args:
        results: Evaluation results
    """
    print("=" * 60)
    print("ROAD MARKING DETECTION EVALUATION SUMMARY")
    print("=" * 60)
    
    for layer_name, layer_results in results.items():
        print(f"\n{layer_name.upper()}:")
        print("-" * 40)
        
        if 'hit_rate' in layer_results:
            hit_rates = layer_results['hit_rate']
            if 'overall' in hit_rates:
                print(f"  Hit Rate: {hit_rates['overall']:.2%}")
        
        if 'continuity_breaks' in layer_results:
            breaks = layer_results['continuity_breaks']
            if 'overall' in breaks:
                print(f"  Breaks per 100m: {breaks['overall']:.1f}")
        
        if 'heading_error' in layer_results:
            errors = layer_results['heading_error']
            if 'overall' in errors:
                print(f"  Median Heading Error: {errors['overall']:.1f}°")
        
        if layer_name == 'arrows':
            if 'overall' in layer_results:
                print(f"  Overall F1 Score: {layer_results['overall']['f1']:.2%}")
    
    print("\n" + "=" * 60)
"""Image preprocessing utilities for normalization and shadow mitigation."""

import numpy as np
import cv2
from typing import Optional, Tuple


def to_gray(img: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale.
    
    Args:
        img: BGR image (H, W, 3)
        
    Returns:
        gray: Grayscale image (H, W)
    """
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization.
    
    Args:
        gray: Grayscale image
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        enhanced: CLAHE enhanced image
    """
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe_obj.apply(gray)


def normalize(
    gray: np.ndarray,
    method: str = 'minmax'
) -> np.ndarray:
    """
    Normalize grayscale image.
    
    Args:
        gray: Grayscale image
        method: Normalization method ('minmax', 'zscore')
        
    Returns:
        normalized: Normalized image (0-255)
    """
    if method == 'minmax':
        min_val = gray.min()
        max_val = gray.max()
        if max_val - min_val > 0:
            normalized = ((gray - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            normalized = gray
    elif method == 'zscore':
        mean = gray.mean()
        std = gray.std()
        if std > 0:
            normalized = ((gray - mean) / std)
            normalized = np.clip(normalized * 50 + 127, 0, 255).astype(np.uint8)
        else:
            normalized = gray
    else:
        normalized = gray
    
    return normalized


def shadow_removal(
    img: np.ndarray,
    kernel_size: int = 21
) -> np.ndarray:
    """
    Remove shadows using illumination-invariant transform.
    
    Args:
        img: BGR image
        kernel_size: Size of Gaussian kernel for shadow detection
        
    Returns:
        corrected: Shadow-corrected image
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    
    rgb[rgb == 0] = 0.001
    
    log_r = np.log(rgb[:, :, 0])
    log_g = np.log(rgb[:, :, 1])
    log_b = np.log(rgb[:, :, 2])
    
    chromaticity_r = log_r - (log_r + log_g + log_b) / 3
    chromaticity_g = log_g - (log_r + log_g + log_b) / 3
    
    illumination_map = cv2.GaussianBlur(
        (log_r + log_g + log_b) / 3,
        (kernel_size, kernel_size),
        0
    )
    
    corrected_r = np.exp(chromaticity_r + illumination_map.mean())
    corrected_g = np.exp(chromaticity_g + illumination_map.mean())
    corrected_b = np.exp(log_b - illumination_map + illumination_map.mean())
    
    corrected = np.stack([corrected_r, corrected_g, corrected_b], axis=2)
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    
    return cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR)


def enhance_lines(
    gray: np.ndarray,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Enhance linear features using directional filters.
    
    Args:
        gray: Grayscale image
        sigma: Standard deviation for Gaussian kernel
        
    Returns:
        enhanced: Line-enhanced image
    """
    kernels = []
    for theta in [0, 45, 90, 135]:
        angle = np.deg2rad(theta)
        kernel = cv2.getGaborKernel(
            (21, 21),
            sigma=sigma,
            theta=angle,
            lambd=10.0,
            gamma=0.5,
            psi=0
        )
        kernels.append(kernel)
    
    responses = []
    for kernel in kernels:
        response = cv2.filter2D(gray, cv2.CV_32F, kernel)
        responses.append(response)
    
    enhanced = np.max(responses, axis=0)
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    
    return enhanced


def preprocess_image(
    img: np.ndarray,
    apply_clahe: bool = True,
    apply_shadow_removal: bool = False,
    apply_line_enhancement: bool = False
) -> np.ndarray:
    """
    Complete preprocessing pipeline for road marking detection.
    
    Args:
        img: BGR input image
        apply_clahe: Whether to apply CLAHE
        apply_shadow_removal: Whether to apply shadow removal
        apply_line_enhancement: Whether to enhance linear features
        
    Returns:
        processed: Preprocessed image
    """
    processed = img.copy()
    
    if apply_shadow_removal:
        processed = shadow_removal(processed)
    
    gray = to_gray(processed)
    
    if apply_clahe:
        gray = clahe(gray)
    
    if apply_line_enhancement:
        gray = enhance_lines(gray)
    
    gray = normalize(gray)
    
    if len(img.shape) == 3:
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        processed = gray
    
    return processed


def augment_for_inference(
    img: np.ndarray,
    brightness_range: Tuple[float, float] = (0.9, 1.1),
    contrast_range: Tuple[float, float] = (0.9, 1.1)
) -> np.ndarray:
    """
    Apply mild augmentation for test-time augmentation.
    
    Args:
        img: Input image
        brightness_range: Range for brightness adjustment
        contrast_range: Range for contrast adjustment
        
    Returns:
        augmented: Augmented image
    """
    brightness = np.random.uniform(*brightness_range)
    contrast = np.random.uniform(*contrast_range)
    
    augmented = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness * 10)
    
    return augmented
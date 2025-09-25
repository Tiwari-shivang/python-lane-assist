"""Dataset loaders for training road marking detection models."""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class RMISegmentationDataset(Dataset):
    """Dataset for semantic segmentation training."""
    
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int = 1024,
        augmentations: Optional[Dict] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize segmentation dataset.
        
        Args:
            images_dir: Directory with images
            masks_dir: Directory with masks
            image_size: Target image size
            augmentations: Augmentation parameters
            class_names: List of class names
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        
        self.class_names = class_names or [
            'lane_center_dashed',
            'lane_center_solid', 
            'lane_edge_solid',
            'stop_bar',
            'crosswalk',
            'hatched'
        ]
        
        self.image_files = list(self.images_dir.glob('*.png')) + list(self.images_dir.glob('*.jpg'))
        self.image_files = sorted(self.image_files)
        
        # Build transforms
        self.transform = self._build_transforms(augmentations)
    
    def _build_transforms(self, augmentations: Optional[Dict]) -> A.Compose:
        """Build augmentation pipeline."""
        transforms = [
            A.Resize(self.image_size, self.image_size),
        ]
        
        if augmentations:
            if augmentations.get('brightness_contrast', False):
                transforms.append(A.RandomBrightnessContrast(p=0.5))
            
            if augmentations.get('gaussian_noise', False):
                transforms.append(A.GaussNoise(p=0.3))
            
            if augmentations.get('motion_blur', False):
                transforms.append(A.MotionBlur(p=0.3))
            
            if augmentations.get('perspective', 0) > 0:
                transforms.append(A.Perspective(scale=augmentations['perspective'], p=0.3))
            
            if augmentations.get('rotate_deg', 0) > 0:
                transforms.append(A.Rotate(limit=augmentations['rotate_deg'], p=0.5))
            
            if augmentations.get('hue_sat', 0) > 0:
                transforms.append(A.HueSaturationValue(
                    hue_shift_limit=augmentations['hue_sat'],
                    sat_shift_limit=augmentations['hue_sat'],
                    p=0.3
                ))
            
            if augmentations.get('shadows', False):
                transforms.append(A.RandomShadow(p=0.3))
        
        transforms.extend([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        return A.Compose(transforms)
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get training sample."""
        image_path = self.image_files[idx]
        image_name = image_path.stem
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load masks
        masks = []
        for class_name in self.class_names:
            mask_path = self.masks_dir / f"{image_name}_{class_name}.png"
            
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype(np.uint8)
            else:
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
            
            masks.append(mask)
        
        masks = np.stack(masks, axis=-1)
        
        # Apply transforms
        transformed = self.transform(image=image, mask=masks)
        image = transformed['image']
        masks = transformed['mask']
        
        # Convert masks to long tensor for CrossEntropy
        masks = masks.permute(2, 0, 1).long()
        
        return image, masks


class RMIArrowDataset(Dataset):
    """Dataset for arrow detection (YOLO format)."""
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_size: int = 1024
    ):
        """
        Initialize arrow detection dataset.
        
        Args:
            images_dir: Directory with images
            labels_dir: Directory with YOLO format labels
            image_size: Target image size
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size
        
        self.image_files = list(self.images_dir.glob('*.png')) + list(self.images_dir.glob('*.jpg'))
        self.image_files = sorted(self.image_files)
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        """Get training sample for YOLO."""
        image_path = self.image_files[idx]
        image = cv2.imread(str(image_path))
        return image, str(image_path)


def create_coco_annotations(
    images_dir: str,
    masks_dir: str,
    output_file: str,
    class_names: List[str]
):
    """
    Create COCO format annotations from masks.
    
    Args:
        images_dir: Directory with images
        masks_dir: Directory with masks
        output_file: Output JSON file
        class_names: List of class names
    """
    images_path = Path(images_dir)
    masks_path = Path(masks_dir)
    
    images = []
    annotations = []
    categories = []
    
    # Create categories
    for i, class_name in enumerate(class_names):
        categories.append({
            'id': i + 1,
            'name': class_name,
            'supercategory': 'road_marking'
        })
    
    image_id = 1
    annotation_id = 1
    
    for image_file in sorted(images_path.glob('*.png')):
        image_name = image_file.name
        image = cv2.imread(str(image_file))
        h, w = image.shape[:2]
        
        images.append({
            'id': image_id,
            'file_name': image_name,
            'width': w,
            'height': h
        })
        
        # Process masks for this image
        for class_id, class_name in enumerate(class_names):
            mask_file = masks_path / f"{image_file.stem}_{class_name}.png"
            
            if mask_file.exists():
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype(np.uint8)
                
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    if cv2.contourArea(contour) < 50:
                        continue
                    
                    # Get bounding box
                    x, y, bbox_w, bbox_h = cv2.boundingRect(contour)
                    
                    # Get segmentation polygon
                    contour = contour.squeeze()
                    if len(contour.shape) == 2 and contour.shape[0] > 2:
                        segmentation = contour.flatten().tolist()
                    else:
                        continue
                    
                    annotations.append({
                        'id': annotation_id,
                        'image_id': image_id,
                        'category_id': class_id + 1,
                        'bbox': [x, y, bbox_w, bbox_h],
                        'area': float(cv2.contourArea(contour.reshape(-1, 1, 2))),
                        'segmentation': [segmentation],
                        'iscrowd': 0
                    })
                    
                    annotation_id += 1
        
        image_id += 1
    
    coco_data = {
        'images': images,
        'annotations': annotations,
        'categories': categories
    }
    
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"Created COCO annotations with {len(images)} images and {len(annotations)} annotations")


def split_dataset(
    images_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05
):
    """
    Split dataset into train/val/test sets.
    
    Args:
        images_dir: Directory with images
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
    """
    images_path = Path(images_dir)
    image_files = list(images_path.glob('*.png')) + list(images_path.glob('*.jpg'))
    image_files = sorted(image_files)
    
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    # Create split directories
    for split in ['train', 'val', 'test']:
        (images_path / split).mkdir(exist_ok=True)
    
    # Split files
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        split_file = images_path / f"{split_name}.txt"
        with open(split_file, 'w') as f:
            for file in files:
                f.write(f"{file.name}\n")
    
    print(f"Dataset split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
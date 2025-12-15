"""
Data Sanity Gate

Pre-training dataset validation to ensure data quality before expensive GPU training.
"""

import json
import time
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from PIL import Image

from .base_gate import BaseGate
from .gate_result import GateResult
from .gate_config import GateConfig


class DataSanityGate(BaseGate):
    """Pre-training dataset validation gate"""
    
    def validate(
        self,
        coco_train_path: Path,
        coco_val_path: Path,
        dataset_version: Optional[str] = None
    ) -> GateResult:
        """
        Validate dataset quality
        
        Args:
            coco_train_path: Path to training COCO JSON
            coco_val_path: Path to validation COCO JSON
            dataset_version: Expected dataset version
            
        Returns:
            GateResult with validation status
        """
        start_time = time.time()
        
        print("\n" + "=" * 80)
        print("Data Sanity Gate - Validating Dataset")
        print("=" * 80)
        
        diagnostics = {}
        metrics = {}
        failures = []
        
        # Convert to Path objects
        coco_train_path = Path(coco_train_path)
        coco_val_path = Path(coco_val_path)
        
        # Load COCO JSON files
        try:
            print("Loading COCO annotations...")
            with open(coco_train_path, 'r') as f:
                train_data = json.load(f)
            with open(coco_val_path, 'r') as f:
                val_data = json.load(f)
            print(f"✓ Loaded training annotations: {coco_train_path}")
            print(f"✓ Loaded validation annotations: {coco_val_path}")
        except Exception as e:
            execution_time = time.time() - start_time
            return self._create_result(
                passed=False,
                message=f"Failed to load COCO annotations: {e}",
                execution_time=execution_time,
                diagnostics={"error": str(e)},
                metrics={},
                failure_reason=f"COCO JSON loading error: {e}"
            )
        
        # 1. Check sample counts
        print("\n1. Checking sample counts...")
        train_count = len(train_data.get('images', []))
        val_count = len(val_data.get('images', []))
        
        diagnostics['train_samples'] = train_count
        diagnostics['val_samples'] = val_count
        metrics['train_sample_count'] = float(train_count)
        metrics['val_sample_count'] = float(val_count)
        
        min_train = self.config.data_sanity.min_train_samples
        min_val = self.config.data_sanity.min_val_samples
        
        if train_count < min_train:
            failures.append(
                f"Insufficient training samples: {train_count} < {min_train} required"
            )
            print(f"  ✗ Training samples: {train_count} (minimum: {min_train})")
        else:
            print(f"  ✓ Training samples: {train_count} (minimum: {min_train})")
        
        if val_count < min_val:
            failures.append(
                f"Insufficient validation samples: {val_count} < {min_val} required"
            )
            print(f"  ✗ Validation samples: {val_count} (minimum: {min_val})")
        else:
            print(f"  ✓ Validation samples: {val_count} (minimum: {min_val})")
        
        # 2. Check image files exist and quality
        if self.config.data_sanity.check_image_quality:
            print("\n2. Checking image files...")
            
            # Get image directory from COCO data or infer from annotation path
            # COCO format typically has images in a separate directory
            # Try to find the image directory
            train_img_dir = self._get_image_directory(coco_train_path, train_data)
            val_img_dir = self._get_image_directory(coco_val_path, val_data)
            
            train_missing, train_corrupted = self._check_image_files(
                train_data, train_img_dir
            )
            val_missing, val_corrupted = self._check_image_files(
                val_data, val_img_dir
            )
            
            total_train_images = len(train_data.get('images', []))
            total_val_images = len(val_data.get('images', []))
            
            train_corrupted_pct = (len(train_corrupted) / total_train_images * 100) if total_train_images > 0 else 0
            val_corrupted_pct = (len(val_corrupted) / total_val_images * 100) if total_val_images > 0 else 0
            
            diagnostics['train_missing_images'] = len(train_missing)
            diagnostics['train_corrupted_images'] = len(train_corrupted)
            diagnostics['val_missing_images'] = len(val_missing)
            diagnostics['val_corrupted_images'] = len(val_corrupted)
            
            metrics['train_corrupted_percent'] = train_corrupted_pct
            metrics['val_corrupted_percent'] = val_corrupted_pct
            
            if train_missing:
                failures.append(f"Missing {len(train_missing)} training images")
                print(f"  ✗ Missing training images: {len(train_missing)}")
            else:
                print(f"  ✓ All training images found")
            
            if val_missing:
                failures.append(f"Missing {len(val_missing)} validation images")
                print(f"  ✗ Missing validation images: {len(val_missing)}")
            else:
                print(f"  ✓ All validation images found")
            
            max_corrupted = self.config.data_sanity.max_corrupted_percent
            if train_corrupted_pct > max_corrupted:
                failures.append(
                    f"Too many corrupted training images: {train_corrupted_pct:.2f}% > {max_corrupted}%"
                )
                print(f"  ✗ Corrupted training images: {train_corrupted_pct:.2f}% (max: {max_corrupted}%)")
            else:
                print(f"  ✓ Corrupted training images: {train_corrupted_pct:.2f}% (max: {max_corrupted}%)")
            
            if val_corrupted_pct > max_corrupted:
                failures.append(
                    f"Too many corrupted validation images: {val_corrupted_pct:.2f}% > {max_corrupted}%"
                )
                print(f"  ✗ Corrupted validation images: {val_corrupted_pct:.2f}% (max: {max_corrupted}%)")
            else:
                print(f"  ✓ Corrupted validation images: {val_corrupted_pct:.2f}% (max: {max_corrupted}%)")
        
        # 3. Check bounding box validity
        if self.config.data_sanity.check_bbox_validity:
            print("\n3. Checking bounding box validity...")
            
            train_invalid_bboxes = self._check_bbox_validity(train_data)
            val_invalid_bboxes = self._check_bbox_validity(val_data)
            
            diagnostics['train_invalid_bboxes'] = len(train_invalid_bboxes)
            diagnostics['val_invalid_bboxes'] = len(val_invalid_bboxes)
            metrics['train_invalid_bbox_count'] = float(len(train_invalid_bboxes))
            metrics['val_invalid_bbox_count'] = float(len(val_invalid_bboxes))
            
            if train_invalid_bboxes:
                failures.append(f"Found {len(train_invalid_bboxes)} invalid training bboxes")
                print(f"  ✗ Invalid training bboxes: {len(train_invalid_bboxes)}")
            else:
                print(f"  ✓ All training bboxes valid")
            
            if val_invalid_bboxes:
                failures.append(f"Found {len(val_invalid_bboxes)} invalid validation bboxes")
                print(f"  ✗ Invalid validation bboxes: {len(val_invalid_bboxes)}")
            else:
                print(f"  ✓ All validation bboxes valid")
        
        # 4. Calculate class distribution
        print("\n4. Calculating class distribution...")
        train_class_dist = self._calculate_class_distribution(train_data)
        val_class_dist = self._calculate_class_distribution(val_data)
        
        diagnostics['train_class_distribution'] = train_class_dist
        diagnostics['val_class_distribution'] = val_class_dist
        
        for class_name, count in train_class_dist.items():
            print(f"  Training - {class_name}: {count} samples")
            metrics[f'train_class_{class_name}_count'] = float(count)
        
        for class_name, count in val_class_dist.items():
            print(f"  Validation - {class_name}: {count} samples")
            metrics[f'val_class_{class_name}_count'] = float(count)
        
        # 5. Validate dataset version
        if self.config.data_sanity.validate_dataset_version and dataset_version:
            print("\n5. Validating dataset version...")
            expected_version = self.config.data_sanity.expected_dataset_version or dataset_version
            
            # Check if version info exists in COCO data
            train_version = train_data.get('info', {}).get('version', 'unknown')
            
            diagnostics['expected_version'] = expected_version
            diagnostics['actual_version'] = train_version
            
            if train_version != expected_version and train_version != 'unknown':
                failures.append(
                    f"Dataset version mismatch: expected {expected_version}, got {train_version}"
                )
                print(f"  ✗ Version mismatch: {train_version} != {expected_version}")
            else:
                print(f"  ✓ Dataset version: {train_version}")
        
        # Calculate execution time
        execution_time = time.time() - start_time
        
        # Determine result
        passed = len(failures) == 0
        
        if passed:
            message = "All data sanity checks passed"
            print("\n" + "=" * 80)
            print("✓ Data Sanity Gate PASSED")
            print("=" * 80)
        else:
            message = f"Data sanity checks failed: {len(failures)} issue(s) found"
            failure_reason = "; ".join(failures)
            print("\n" + "=" * 80)
            print("✗ Data Sanity Gate FAILED")
            print("=" * 80)
            for failure in failures:
                print(f"  - {failure}")
            
            return self._create_result(
                passed=False,
                message=message,
                execution_time=execution_time,
                diagnostics=diagnostics,
                metrics=metrics,
                failure_reason=failure_reason
            )
        
        return self._create_result(
            passed=True,
            message=message,
            execution_time=execution_time,
            diagnostics=diagnostics,
            metrics=metrics
        )
    
    def _get_image_directory(self, coco_path: Path, coco_data: Dict) -> Path:
        """
        Determine image directory from COCO annotation path
        
        Args:
            coco_path: Path to COCO JSON file
            coco_data: COCO format data
            
        Returns:
            Path to image directory
        """
        # Common COCO structures:
        # 1. ./coco/annotations/instances_train2017.json -> ./coco/train2017/
        # 2. ./dataset/train/annotations.json -> ./dataset/train/images/
        # 3. ./annotations.json -> ./images/
        
        # Try to infer from first image file_name
        if coco_data.get('images'):
            first_image = coco_data['images'][0]['file_name']
            
            # Check if it's a relative path with directory
            if '/' in first_image or '\\' in first_image:
                # Image path includes directory, use annotation parent
                return coco_path.parent.parent
            
        # Check common patterns
        coco_parent = coco_path.parent
        
        # Pattern: ./coco/annotations/instances_train2017.json
        if coco_parent.name == 'annotations':
            # Look for train2017 or val2017 directory
            if 'train' in coco_path.name:
                img_dir = coco_parent.parent / 'train2017'
                if img_dir.exists():
                    return img_dir
            elif 'val' in coco_path.name:
                img_dir = coco_parent.parent / 'val2017'
                if img_dir.exists():
                    return img_dir
        
        # Pattern: ./dataset/train/annotations.json -> ./dataset/train/images/
        images_dir = coco_parent / 'images'
        if images_dir.exists():
            return images_dir
        
        # Default: same directory as annotations
        return coco_parent
    
    def _check_image_files(
        self,
        coco_data: Dict,
        images_dir: Path
    ) -> Tuple[List[str], List[str]]:
        """
        Check if all image files exist and are readable
        
        Args:
            coco_data: COCO format data
            images_dir: Directory containing images
            
        Returns:
            Tuple of (missing_files, corrupted_files)
        """
        missing = []
        corrupted = []
        
        images = coco_data.get('images', [])
        
        for img_info in images:
            file_name = img_info.get('file_name', '')
            img_path = images_dir / file_name
            
            # Check if file exists
            if not img_path.exists():
                missing.append(file_name)
                continue
            
            # Check if file is readable and not corrupted
            try:
                with Image.open(img_path) as img:
                    img.verify()  # Verify it's a valid image
                
                # Check file size
                if img_path.stat().st_size == 0:
                    corrupted.append(file_name)
            except Exception:
                corrupted.append(file_name)
        
        return missing, corrupted
    
    def _check_bbox_validity(self, coco_data: Dict) -> List[Dict[str, Any]]:
        """
        Check if all bounding boxes are within image boundaries
        
        Args:
            coco_data: COCO format data
            
        Returns:
            List of invalid bbox annotations
        """
        invalid_bboxes = []
        
        # Create image ID to dimensions mapping
        img_dims = {
            img['id']: (img['width'], img['height'])
            for img in coco_data.get('images', [])
        }
        
        annotations = coco_data.get('annotations', [])
        
        for ann in annotations:
            img_id = ann.get('image_id')
            bbox = ann.get('bbox', [])
            
            if img_id not in img_dims or len(bbox) != 4:
                invalid_bboxes.append({
                    'annotation_id': ann.get('id'),
                    'image_id': img_id,
                    'reason': 'missing_image_or_invalid_bbox_format'
                })
                continue
            
            img_width, img_height = img_dims[img_id]
            x, y, w, h = bbox
            
            # Check if bbox is within image boundaries
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                invalid_bboxes.append({
                    'annotation_id': ann.get('id'),
                    'image_id': img_id,
                    'bbox': bbox,
                    'reason': 'negative_or_zero_dimensions'
                })
            elif x + w > img_width or y + h > img_height:
                invalid_bboxes.append({
                    'annotation_id': ann.get('id'),
                    'image_id': img_id,
                    'bbox': bbox,
                    'image_dims': (img_width, img_height),
                    'reason': 'bbox_outside_image_boundaries'
                })
        
        return invalid_bboxes
    
    def _calculate_class_distribution(self, coco_data: Dict) -> Dict[str, int]:
        """
        Calculate class distribution statistics
        
        Args:
            coco_data: COCO format data
            
        Returns:
            Dictionary mapping class names to counts
        """
        # Create category ID to name mapping
        categories = {
            cat['id']: cat['name']
            for cat in coco_data.get('categories', [])
        }
        
        # Count annotations per category
        class_counts = {}
        for ann in coco_data.get('annotations', []):
            cat_id = ann.get('category_id')
            cat_name = categories.get(cat_id, f'unknown_{cat_id}')
            class_counts[cat_name] = class_counts.get(cat_name, 0) + 1
        
        return class_counts

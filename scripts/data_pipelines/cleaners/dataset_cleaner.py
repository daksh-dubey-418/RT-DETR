
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from tqdm import tqdm
from .base_cleaner import BaseCleaner
from ..core import FileUtils
import shutil
from typing import Iterable


class DatasetCleaner(BaseCleaner):
    """
    Clean dataset by removing unmatched/corrupted files 
    and cropping black borders (Overwriting originals).
    """
    
    def clean(self) -> Dict[str, any]:
        """
        Clean dataset.
        1. Remove unmatched masks.
        2. Remove corrupted files.
        3. Crop black borders (Syncs Image & Mask, Overwrites files).
        
        Returns:
            Cleaning statistics
        """
        stats = {
            "removed_masks": 0,
            "removed_images": 0,
            "removed_corrupted": 0,
            "cropped_pairs": 0
        }
        
        images_dir = self.config.input_dir / "images"
        masks_dir = self.config.input_dir / "masks"
        sources = getattr(self.config, "external_sources", [])
        ingest_stats = self._ingest_external_sources(sources, images_dir, masks_dir)
        stats.update(ingest_stats)
        
        if not images_dir.exists() or not masks_dir.exists():
            self.logger.error("Images or masks directory not found")
            return stats
        
        # 1. Remove unmatched masks
        if self.config.remove_unmatched:
            stats["removed_masks"] = self._remove_unmatched_masks(
                images_dir,
                masks_dir
            )
        
        # 2. Remove corrupted files
        if self.config.check_corrupted:
            stats["removed_corrupted"] = self._remove_corrupted_files(
                images_dir,
                masks_dir
            )

        # 3. Synchronized Cropping (Overwriting) - run once if enabled
        if getattr(self.config, 'crop_borders', True):
            stats["cropped_pairs"] = self._crop_synced_borders(
                images_dir, 
                masks_dir
            )
        
        return stats
        
    
    def analyze(self) -> Dict[str, any]:
        """Analyze dataset without cleaning."""
        images_dir = self.config.input_dir / "images"
        masks_dir = self.config.input_dir / "masks"
        
        if not images_dir.exists() or not masks_dir.exists():
            return {"error": "Directories not found"}
        
        image_stems = FileUtils.get_file_stems(
            images_dir,
            self.config.image_extensions
        )
        mask_stems = FileUtils.get_file_stems(
            masks_dir,
            self.config.mask_extensions
        )
        
        matched = image_stems & mask_stems
        unmatched_images = image_stems - mask_stems
        unmatched_masks = mask_stems - image_stems
        
        class_counts = self._count_by_class(images_dir)
        
        return {
            "total_images": len(image_stems),
            "total_masks": len(mask_stems),
            "matched_pairs": len(matched),
            "unmatched_images": len(unmatched_images),
            "unmatched_masks": len(unmatched_masks),
            "class_counts": class_counts
        }
    def _ingest_external_sources(self, sources: Iterable[Path], images_dir: Path, masks_dir: Path) -> Dict[str, int]:
        stats = {"imported_images": 0, "imported_masks": 0, "import_errors": 0}
        for src in sources or []:
            src = Path(src)
            if not src.exists():
                continue
            for sub, target in (("images", images_dir), ("masks", masks_dir)):
                src_dir = src / sub
                if not src_dir.exists():
                    continue
                target.mkdir(parents=True, exist_ok=True)
                # add tqdm here
                for f in tqdm(list(src_dir.iterdir()), desc=f"Importing {sub} from {src.name}"):
                    if not f.is_file():
                        continue
                    dest = target / f.name
                    try:
                        if not self.config.dry_run:
                            if dest.exists():
                                continue  # skip existing (no overwrite)
                            shutil.copy2(f, dest)
                        if sub == "images":
                            stats["imported_images"] += 1
                        else:
                            stats["imported_masks"] += 1
                    except Exception:
                        stats["import_errors"] += 1
                        self.logger.warning(f"Failed to import {f}", exc_info=True)
        return stats
    # ---------------------------------------------------------
    # CROPPING LOGIC (With Overwrite)
    # ---------------------------------------------------------

    def _crop_synced_borders(self, images_dir: Path, masks_dir: Path) -> int:
        # """
        # Calculates crop box from Image, applies to BOTH, and OVERWRITES.
        # """
        # image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
        # mask_stems = FileUtils.get_file_stems(masks_dir, self.config.mask_extensions)
        
        # # Only process matched pairs
        # valid_stems = image_stems & mask_stems
        # cropped_count = 0

        # for stem in tqdm(valid_stems, desc="Cropping & Overwriting"):
        #     # 1. Resolve full paths
        #     img_path = self._find_file(images_dir, stem, self.config.image_extensions)
        #     mask_path = self._find_file(masks_dir, stem, self.config.mask_extensions)

        #     if not img_path or not mask_path:
        #         continue

        #     # 2. Load Files
        #     # Load Image (Color)
        #     image = cv2.imread(str(img_path))
        #     # Load Mask (Grayscale)
        #     mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        #     if image is None or mask is None:
        #         continue

        #     # Verify dimensions match
        #     if image.shape[:2] != mask.shape[:2]:
        #         self.logger.warning(f"Skipping {stem}: Dimension mismatch.")
        #         continue

        #     # 3. Calculate Box (Based on Image content)
        #     box = self._get_scope_box(image)
            
        #     if box:
        #         x, y, w, h = box
                
        #         # Check if crop is actually needed (if box == full image, skip)
        #         h_img, w_img = image.shape[:2]
        #         if w == w_img and h == h_img:
        #             continue

        #         # 4. Apply Crop to Both
        #         crop_img = image[y:y+h, x:x+w]
        #         crop_mask = mask[y:y+h, x:x+w]

        #         # 5. OVERWRITE Original Files
        #         if not self.config.dry_run:
        #             # Write back to the exact same paths
        #             cv2.imwrite(str(img_path), crop_img)
        #             cv2.imwrite(str(mask_path), crop_mask)
        #             # self.logger.info(f"Overwrote cropped: {stem}")
                
        #         cropped_count += 1
            
        # return cropped_count
        """
        1. Calculates crop box from Image.
        2. Crops Image and Mask.
        3. Pads both to be perfectly SQUARE (Letterboxing).
        4. Overwrites original files.
        """
        image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
        mask_stems = FileUtils.get_file_stems(masks_dir, self.config.mask_extensions)
        
        valid_stems = image_stems & mask_stems
        processed_count = 0

        for stem in tqdm(valid_stems, desc="Cropping & Squaring"):
            img_path = self._find_file(images_dir, stem, self.config.image_extensions)
            mask_path = self._find_file(masks_dir, stem, self.config.mask_extensions)

            if not img_path or not mask_path: continue

            # Load Files
            image = cv2.imread(str(img_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None: continue
            if image.shape[:2] != mask.shape[:2]: continue

            # 1. Get Tight Box (Rectangle)
            box = self._get_scope_box(image)
            
            if box:
                x, y, w, h = box
                
                # Check if strict crop is needed
                h_img, w_img = image.shape[:2]
                
                # Extract the tight crop first
                crop_img = image[y:y+h, x:x+w]
                crop_mask = mask[y:y+h, x:x+w]

                # 2. Letterbox (Pad to Square)
                # We perform this even if we didn't crop, to ensure square input
                square_img = self._pad_to_square(crop_img, pad_value=(0,0,0))
                square_mask = self._pad_to_square(crop_mask, pad_value=0)

                # 3. Check if the result is actually different/useful
                # If the original was already square and tight, we might just be overwriting same data
                # But to be safe for RT-DETR, we ensure it's saved.

                if not self.config.dry_run:
                    cv2.imwrite(str(img_path), square_img)
                    cv2.imwrite(str(mask_path), square_mask)
                
                processed_count += 1
            
        return processed_count
    def _pad_to_square(self, img: np.ndarray, pad_value) -> np.ndarray:
        """
        Adds padding to the shorter side of the image to make it a perfect square.
        Centers the content.
        """
        old_h, old_w = img.shape[:2]
        target_dim = max(old_h, old_w)

        # Calculate total padding needed
        delta_w = target_dim - old_w
        delta_h = target_dim - old_h
        
        # Split padding to center the image (floor division for top/left, remainder for bot/right)
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)

        # Apply padding
        # cv2.BORDER_CONSTANT adds a solid color border
        return cv2.copyMakeBorder(
            img, 
            top, bottom, left, right, 
            cv2.BORDER_CONSTANT, 
            value=pad_value
        )
    def _get_scope_box(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        # """
        # Robustly finds the active endoscopic circle.
        # """
        # # Grayscale & Blur
        # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # # Threshold (30 is safer for dark backgrounds)
        # _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

        # # Morphological Ops
        # kernel = np.ones((15, 15), np.uint8)
        # mask_morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel) 
        # mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN, kernel)

        # # Find Contours
        # contours, _ = cv2.findContours(mask_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # if not contours:
        #     return None

        # # Largest Contour
        # c = max(contours, key=cv2.contourArea)
        # x, y, w, h = cv2.boundingRect(c)

        # # Sanity Check (Ignore tiny noise < 10% of image)
        # total_area = img.shape[0] * img.shape[1]
        # if (w * h) < (0.10 * total_area):
        #     return None

        # return (x, y, w, h)
        """
        Robustly finds the active endoscopic circle.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

        kernel = np.ones((15, 15), np.uint8)
        mask_morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel) 
        mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None

        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        total_area = img.shape[0] * img.shape[1]
        if (w * h) < (0.10 * total_area): return None

        return (x, y, w, h)

    # ---------------------------------------------------------
    # EXISTING HELPER METHODS
    # ---------------------------------------------------------

    def _remove_unmatched_masks(self, images_dir: Path, masks_dir: Path) -> int:
        """Remove masks without corresponding images."""
        image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
        removed = 0
        
        mask_files = []
        for ext in self.config.mask_extensions:
            mask_files.extend(list(masks_dir.glob(f"*{ext}")))
            
        for mask_file in tqdm(mask_files, desc="Checking unmatched masks"):
            if mask_file.stem not in image_stems:
                if not self.config.dry_run:
                    mask_file.unlink()
                self.logger.info(f"Removed unmatched mask: {mask_file.name}")
                removed += 1
        return removed
    
    def _remove_corrupted_files(self, images_dir: Path, masks_dir: Path) -> int:
        """Remove corrupted image and mask files."""
        removed = 0
        
        # Check images
        for img_file in tqdm(list(images_dir.glob('*')), desc="Checking images"):
            if img_file.is_file() and not FileUtils.is_image_valid(img_file):
                if not self.config.dry_run:
                    img_file.unlink()
                self.logger.warning(f"Removed corrupted image: {img_file.name}")
                removed += 1
        
        # Check masks
        for mask_file in tqdm(list(masks_dir.glob('*')), desc="Checking masks"):
            if mask_file.is_file() and not FileUtils.is_image_valid(mask_file):
                if not self.config.dry_run:
                    mask_file.unlink()
                self.logger.warning(f"Removed corrupted mask: {mask_file.name}")
                removed += 1
        return removed
    
    def _count_by_class(self, images_dir: Path) -> Dict[str, int]:
        """Count images by class based on filename suffixes."""
        class_counts = {}
        for img_file in images_dir.glob('*'):
            if not img_file.is_file(): continue
            stem = img_file.stem
            if '_' in stem:
                class_name = stem.split('_')[-1]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            else:
                class_counts['other'] = class_counts.get('other', 0) + 1
        return class_counts

    def _find_file(self, directory: Path, stem: str, extensions: list) -> Optional[Path]:
        """Helper to find the full path of a file."""
        for ext in extensions:
            path = directory / f"{stem}{ext}"
            if path.exists():
                return path
        return None
    import cv2
# import cv2
# import numpy as np
# from pathlib import Path
# from typing import Dict, Optional, Tuple
# from tqdm import tqdm
# from .base_cleaner import BaseCleaner
# from ..core import FileUtils


# class DatasetCleaner(BaseCleaner):
#     """
#     Clean dataset by removing unmatched/corrupted files 
#     and cropping black borders + Padding to Square (Letterboxing).
#     """
    
#     def clean(self) -> Dict[str, any]:
#         stats = {
#             "removed_masks": 0,
#             "removed_images": 0,
#             "removed_corrupted": 0,
#             "cropped_pairs": 0
#         }
        
#         images_dir = self.config.input_dir / "images"
#         masks_dir = self.config.input_dir / "masks"
        
#         if not images_dir.exists() or not masks_dir.exists():
#             self.logger.error("Images or masks directory not found")
#             return stats
        
#         # 1. Remove unmatched masks
#         if self.config.remove_unmatched:
#             stats["removed_masks"] = self._remove_unmatched_masks(images_dir, masks_dir)
        
#         # 2. Remove corrupted files
#         if self.config.check_corrupted:
#             stats["removed_corrupted"] = self._remove_corrupted_files(images_dir, masks_dir)

#         # 3. Synchronized Cropping + Squaring (Overwriting)
#         if getattr(self.config, 'crop_borders', True): 
#             stats["cropped_pairs"] = self._crop_synced_borders(images_dir, masks_dir)
        
#         return stats
#     def analyze(self) -> Dict[str, any]:
#         """Analyze dataset without cleaning."""
#         images_dir = self.config.input_dir / "images"
#         masks_dir = self.config.input_dir / "masks"
        
#         if not images_dir.exists() or not masks_dir.exists():
#             return {"error": "Directories not found"}
        
#         image_stems = FileUtils.get_file_stems(
#             images_dir,
#             self.config.image_extensions
#         )
#         mask_stems = FileUtils.get_file_stems(
#             masks_dir,
#             self.config.mask_extensions
#         )
        
#         matched = image_stems & mask_stems
#         unmatched_images = image_stems - mask_stems
#         unmatched_masks = mask_stems - image_stems
        
#         class_counts = self._count_by_class(images_dir)
        
#         return {
#             "total_images": len(image_stems),
#             "total_masks": len(mask_stems),
#             "matched_pairs": len(matched),
#             "unmatched_images": len(unmatched_images),
#             "unmatched_masks": len(unmatched_masks),
#             "class_counts": class_counts
#         }
    
#     # ---------------------------------------------------------
#     # CROPPING & SQUARING LOGIC
#     # ---------------------------------------------------------

#     def _crop_synced_borders(self, images_dir: Path, masks_dir: Path) -> int:
#         """
#         1. Calculates crop box from Image.
#         2. Crops Image and Mask.
#         3. Pads both to be perfectly SQUARE (Letterboxing).
#         4. Overwrites original files.
#         """
#         image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
#         mask_stems = FileUtils.get_file_stems(masks_dir, self.config.mask_extensions)
        
#         valid_stems = image_stems & mask_stems
#         processed_count = 0

#         for stem in tqdm(valid_stems, desc="Cropping & Squaring"):
#             img_path = self._find_file(images_dir, stem, self.config.image_extensions)
#             mask_path = self._find_file(masks_dir, stem, self.config.mask_extensions)

#             if not img_path or not mask_path: continue

#             # Load Files
#             image = cv2.imread(str(img_path))
#             mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

#             if image is None or mask is None: continue
#             if image.shape[:2] != mask.shape[:2]: continue

#             # 1. Get Tight Box (Rectangle)
#             box = self._get_scope_box(image)
            
#             if box:
#                 x, y, w, h = box
                
#                 # Check if strict crop is needed
#                 h_img, w_img = image.shape[:2]
                
#                 # Extract the tight crop first
#                 crop_img = image[y:y+h, x:x+w]
#                 crop_mask = mask[y:y+h, x:x+w]

#                 # 2. Letterbox (Pad to Square)
#                 # We perform this even if we didn't crop, to ensure square input
#                 square_img = self._pad_to_square(crop_img, pad_value=(0,0,0))
#                 square_mask = self._pad_to_square(crop_mask, pad_value=0)

#                 # 3. Check if the result is actually different/useful
#                 # If the original was already square and tight, we might just be overwriting same data
#                 # But to be safe for RT-DETR, we ensure it's saved.

#                 if not self.config.dry_run:
#                     cv2.imwrite(str(img_path), square_img)
#                     cv2.imwrite(str(mask_path), square_mask)
                
#                 processed_count += 1
            
#         return processed_count

#     def _pad_to_square(self, img: np.ndarray, pad_value) -> np.ndarray:
#         """
#         Adds padding to the shorter side of the image to make it a perfect square.
#         Centers the content.
#         """
#         old_h, old_w = img.shape[:2]
#         target_dim = max(old_h, old_w)

#         # Calculate total padding needed
#         delta_w = target_dim - old_w
#         delta_h = target_dim - old_h
        
#         # Split padding to center the image (floor division for top/left, remainder for bot/right)
#         top, bottom = delta_h // 2, delta_h - (delta_h // 2)
#         left, right = delta_w // 2, delta_w - (delta_w // 2)

#         # Apply padding
#         # cv2.BORDER_CONSTANT adds a solid color border
#         return cv2.copyMakeBorder(
#             img, 
#             top, bottom, left, right, 
#             cv2.BORDER_CONSTANT, 
#             value=pad_value
#         )

#     def _get_scope_box(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
#         """
#         Robustly finds the active endoscopic circle.
#         """
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         blurred = cv2.GaussianBlur(gray, (5, 5), 0)
#         _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

#         kernel = np.ones((15, 15), np.uint8)
#         mask_morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel) 
#         mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN, kernel)

#         contours, _ = cv2.findContours(mask_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         if not contours: return None

#         c = max(contours, key=cv2.contourArea)
#         x, y, w, h = cv2.boundingRect(c)

#         total_area = img.shape[0] * img.shape[1]
#         if (w * h) < (0.10 * total_area): return None

#         return (x, y, w, h)
    
#     def _remove_unmatched_masks(self, images_dir: Path, masks_dir: Path) -> int:
#         """Remove masks without corresponding images."""
#         image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
#         removed = 0
        
#         mask_files = []
#         for ext in self.config.mask_extensions:
#             mask_files.extend(list(masks_dir.glob(f"*{ext}")))
            
#         for mask_file in tqdm(mask_files, desc="Checking unmatched masks"):
#             if mask_file.stem not in image_stems:
#                 if not self.config.dry_run:
#                     mask_file.unlink()
#                 self.logger.info(f"Removed unmatched mask: {mask_file.name}")
#                 removed += 1
#         return removed
    
#     def _remove_corrupted_files(self, images_dir: Path, masks_dir: Path) -> int:
#         """Remove corrupted image and mask files."""
#         removed = 0
        
#         # Check images
#         for img_file in tqdm(list(images_dir.glob('*')), desc="Checking images"):
#             if img_file.is_file() and not FileUtils.is_image_valid(img_file):
#                 if not self.config.dry_run:
#                     img_file.unlink()
#                 self.logger.warning(f"Removed corrupted image: {img_file.name}")
#                 removed += 1
        
#         # Check masks
#         for mask_file in tqdm(list(masks_dir.glob('*')), desc="Checking masks"):
#             if mask_file.is_file() and not FileUtils.is_image_valid(mask_file):
#                 if not self.config.dry_run:
#                     mask_file.unlink()
#                 self.logger.warning(f"Removed corrupted mask: {mask_file.name}")
#                 removed += 1
#         return removed
    
#     def _count_by_class(self, images_dir: Path) -> Dict[str, int]:
#         """Count images by class based on filename suffixes."""
#         class_counts = {}
#         for img_file in images_dir.glob('*'):
#             if not img_file.is_file(): continue
#             stem = img_file.stem
#             if '_' in stem:
#                 class_name = stem.split('_')[-1]
#                 class_counts[class_name] = class_counts.get(class_name, 0) + 1
#             else:
#                 class_counts['other'] = class_counts.get('other', 0) + 1
#         return class_counts

    # def _find_file(self, directory: Path, stem: str, extensions: list) -> Optional[Path]:
    #     """Helper to find the full path of a file."""
    #     for ext in extensions:
    #         path = directory / f"{stem}{ext}"
    #         if path.exists():
    #             return path
    #     return None
# import cv2
# import numpy as np
# import os
# import sys

# def crop_with_debug(image_path):
#     if not os.path.exists(image_path):
#         print("File not found.")
#         return

#     img = cv2.imread(image_path)
#     if img is None:
#         print("Could not read image.")
#         return

#     # 1. Grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # 2. INCREASED Threshold (10 -> 40)
#     # We increase this to 40. This means anything darker than dark-gray
#     # will be considered "Background" and ignored.
#     _, thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)

#     # 3. Morphological Open (Erosion followed by Dilation)
#     # This removes small white noise (like text or dust) from the background
#     kernel = np.ones((5,5), np.uint8)
#     mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

#     # 4. Find Contours
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     if not contours:
#         print("Error: Image became fully black. The threshold (40) might be too high.")
#         return

#     # 5. Find Largest Contour
#     c = max(contours, key=cv2.contourArea)
#     x, y, w, h = cv2.boundingRect(c)

#     # --- DEBUGGING SAVES ---
#     file_dir, filename = os.path.split(image_path)
#     name, ext = os.path.splitext(filename)

#     # Save the Mask (This shows what the computer thinks is "White")
#     cv2.imwrite(os.path.join(file_dir, f"{name}_debug_mask{ext}"), mask)

#     # Save the Box (Draws the rectangle on the original image)
#     debug_box_img = img.copy()
#     cv2.rectangle(debug_box_img, (x, y), (x+w, y+h), (0, 255, 0), 3) # Green box
#     cv2.imwrite(os.path.join(file_dir, f"{name}_debug_box{ext}"), debug_box_img)

#     # --- CROP ---
#     # Check if we are accidentally detecting the whole image
#     h_img, w_img = img.shape[:2]
#     if w == w_img and h == h_img:
#         print("FAILED: The script detected the entire image as the scope.")
#         print("Check the '_debug_mask' image. If the background is white, increase threshold.")
#     else:
#         cropped_img = img[y:y+h, x:x+w]
#         cv2.imwrite(os.path.join(file_dir, f"{name}_cropped{ext}"), cropped_img)
#         print(f"Success. Cropped image saved as: {name}_cropped{ext}")

# if __name__ == "__main__":
#     # REPLACE THIS with your specific image name
#     input_image = "test.jpg" 
    
#     if len(sys.argv) > 1:
#         input_image = sys.argv[1]

#     crop_with_debug(input_image)
# # Change 'test_image.jpg' to the name of your file
# if __name__ == "__main__":
#     # You can pass the image path directly here
#     input_image = r"C:\Users\devel\Desktop\Polpy\scripts\data_pipelines\cleaners\image.png" 
    
#     # If you want to drag and drop file onto script in terminal:
#     if len(sys.argv) > 1:
#         input_image = sys.argv[1]

#     crop_with_debug(input_image)

import cv2
import numpy as np
import os
import sys

def get_scope_bounding_box(img):
    """
    Analyzes the image to find the bounding box (x, y, w, h) 
    of the active scope area.
    """
    # 1. Grayscale & Blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Threshold
    # Using 30 to avoid selecting dark-gray backgrounds as part of the scope
    _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

    # 3. Morphological Closing & Opening
    # Close: Fills dark holes inside the scope (e.g., deep dark colon views)
    # Open: Removes white noise/speckles from the black background
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 4. Find Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 5. Get Largest Contour
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # 6. Safety Check: Minimum Area
    # If the found box is less than 10% of the image, it's likely noise/glare.
    total_area = img.shape[0] * img.shape[1]
    if (w * h) < (0.10 * total_area):
        print("Warning: Detected area is too small (glare?). Skipping crop.")
        return None

    return (x, y, w, h)

def sync_crop(image_path, mask_path):
    # --- 1. Validation ---
    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print("Error: Image or Mask file not found.")
        return

    # --- 2. Load Files ---
    img = cv2.imread(image_path)
    # Load mask as Grayscale (important!)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if img is None or mask is None:
        print("Error: Could not read files.")
        return

    # Check dimensions match before we start
    if img.shape[:2] != mask.shape[:2]:
        print(f"CRITICAL ERROR: Dimension mismatch!")
        print(f"Image: {img.shape[:2]}, Mask: {mask.shape[:2]}")
        print("Cannot process incompatible pairs.")
        return

    print(f"Processing: {os.path.basename(image_path)}")
    print(f"Original Dim: {img.shape[1]}x{img.shape[0]}")

    # --- 3. Calculate Crop (Based on IMAGE) ---
    box = get_scope_bounding_box(img)

    if box is None:
        print("Could not detect scope view. Saving copies without cropping.")
        # Logic: If we fail to detect, we usually shouldn't crop.
        final_img = img
        final_mask = mask
    else:
        x, y, w, h = box
        print(f"Detected Scope Box: x={x}, y={y}, w={w}, h={h}")

        # --- 4. Apply Crop to BOTH ---
        final_img = img[y:y+h, x:x+w]
        final_mask = mask[y:y+h, x:x+w]
        
        print(f"New Dim: {final_img.shape[1]}x{final_img.shape[0]}")

    # --- 5. Save Results ---
    # We will save them with a suffix so we don't overwrite originals yet
    img_dir, img_name = os.path.split(image_path)
    mask_dir, mask_name = os.path.split(mask_path)
    
    new_img_name = os.path.splitext(img_name)[0] + "_cropped.jpg"
    new_mask_name = os.path.splitext(mask_name)[0] + "_cropped.png"
    
    save_img_path = os.path.join(img_dir, new_img_name)
    save_mask_path = os.path.join(mask_dir, new_mask_name)

    cv2.imwrite(save_img_path, final_img)
    cv2.imwrite(save_mask_path, final_mask)

    print(f"Saved: {new_img_name}")
    print(f"Saved: {new_mask_name}")
    print("-" * 30)

# --- EXECUTION ---
if __name__ == "__main__":
    # CHANGE THESE PATHS TO TEST
    # --------------------------
    my_image = r"C:\Users\devel\Desktop\Polpy\scripts\data_pipelines\cleaners\image.png"
    my_mask  = r"C:\Users\devel\Desktop\Polpy\scripts\data_pipelines\cleaners\image_debug_mask.png"
    # --------------------------

    # Allow command line arguments: python sync_crop.py img.jpg mask.png
    if len(sys.argv) == 3:
        my_image = sys.argv[1]
        my_mask = sys.argv[2]

    sync_crop(my_image, my_mask)


# """Generic dataset cleaner with Synchronized Overwrite Cropping."""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from tqdm import tqdm
from .base_cleaner import BaseCleaner
from ..core import FileUtils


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

        # 3. Synchronized Cropping (Overwriting)
        # We assume you want this to run. If you have a config flag, use it here.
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
    
    # ---------------------------------------------------------
    # CROPPING LOGIC (With Overwrite)
    # ---------------------------------------------------------

    def _crop_synced_borders(self, images_dir: Path, masks_dir: Path) -> int:
        """
        Calculates crop box from Image, applies to BOTH, and OVERWRITES.
        """
        image_stems = FileUtils.get_file_stems(images_dir, self.config.image_extensions)
        mask_stems = FileUtils.get_file_stems(masks_dir, self.config.mask_extensions)
        
        # Only process matched pairs
        valid_stems = image_stems & mask_stems
        cropped_count = 0

        for stem in tqdm(valid_stems, desc="Cropping & Overwriting"):
            # 1. Resolve full paths
            img_path = self._find_file(images_dir, stem, self.config.image_extensions)
            mask_path = self._find_file(masks_dir, stem, self.config.mask_extensions)

            if not img_path or not mask_path:
                continue

            # 2. Load Files
            # Load Image (Color)
            image = cv2.imread(str(img_path))
            # Load Mask (Grayscale)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                continue

            # Verify dimensions match
            if image.shape[:2] != mask.shape[:2]:
                self.logger.warning(f"Skipping {stem}: Dimension mismatch.")
                continue

            # 3. Calculate Box (Based on Image content)
            box = self._get_scope_box(image)
            
            if box:
                x, y, w, h = box
                
                # Check if crop is actually needed (if box == full image, skip)
                h_img, w_img = image.shape[:2]
                if w == w_img and h == h_img:
                    continue

                # 4. Apply Crop to Both
                crop_img = image[y:y+h, x:x+w]
                crop_mask = mask[y:y+h, x:x+w]

                # 5. OVERWRITE Original Files
                if not self.config.dry_run:
                    # Write back to the exact same paths
                    cv2.imwrite(str(img_path), crop_img)
                    cv2.imwrite(str(mask_path), crop_mask)
                    # self.logger.info(f"Overwrote cropped: {stem}")
                
                cropped_count += 1
            
        return cropped_count

    def _get_scope_box(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Robustly finds the active endoscopic circle.
        """
        # Grayscale & Blur
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Threshold (30 is safer for dark backgrounds)
        _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

        # Morphological Ops
        kernel = np.ones((15, 15), np.uint8)
        mask_morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel) 
        mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN, kernel)

        # Find Contours
        contours, _ = cv2.findContours(mask_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Largest Contour
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        # Sanity Check (Ignore tiny noise < 10% of image)
        total_area = img.shape[0] * img.shape[1]
        if (w * h) < (0.10 * total_area):
            return None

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
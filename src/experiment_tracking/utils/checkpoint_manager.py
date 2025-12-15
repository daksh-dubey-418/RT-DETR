"""
Checkpoint Manager - Production Storage Optimization

Manages training checkpoint lifecycle with focus on S3 storage efficiency:
- Automatic cleanup of intermediate checkpoints
- Retention of best and last checkpoints only
- Storage usage tracking and reporting
- S3-compatible design

Estimated storage savings: 60-80% per training run
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import os
import shutil
from datetime import datetime


class CheckpointManager:
    """
    Manages checkpoint lifecycle with storage optimization.
    
    Designed for S3 deployment but works with local storage too.
    """
    
    # Patterns for checkpoints to KEEP
    KEEP_PATTERNS = ['best.pth', 'last.pth', 'final.pth']
    
    # Pattern for intermediate checkpoints to DELETE
    CHECKPOINT_PATTERN = 'checkpoint'
    
    def __init__(self, output_dir: Path, keep_patterns: Optional[List[str]] = None):
        """
        Initialize Checkpoint Manager.
        
        Args:
            output_dir: Training output directory
            keep_patterns: List of filename patterns to keep (defaults to KEEP_PATTERNS)
        """
        self.output_dir = Path(output_dir)
        self.keep_patterns = keep_patterns or self.KEEP_PATTERNS
        self.cleanup_stats = {
            'deleted_files': [],
            'kept_files': [],
            'storage_freed_mb': 0.0,
            'cleanup_time': None
        }
    
    def should_keep_file(self, file_path: Path) -> bool:
        """
        Determine if checkpoint file should be kept.
        
        Args:
            file_path: Path to checkpoint file
            
        Returns:
            True if file should be kept, False if it can be deleted
        """
        filename = file_path.name
        
        # Keep if matches any keep pattern
        for pattern in self.keep_patterns:
            if pattern in filename:
                return True
        
        return False
    
    def find_intermediate_checkpoints(self) -> List[Path]:
        """
        Find all intermediate checkpoint files that can be deleted.
        
        Returns:
            List of checkpoint files to delete
        """
        if not self.output_dir.exists():
            return []
        
        to_delete = []
        
        # Find all .pth files
        for file_path in self.output_dir.glob('*.pth'):
            # Check if it's an intermediate checkpoint
            if self.CHECKPOINT_PATTERN in file_path.name.lower():
                if not self.should_keep_file(file_path):
                    to_delete.append(file_path)
        
        return to_delete
    
    def get_file_size_mb(self, file_path: Path) -> float:
        """Get file size in MB"""
        try:
            return file_path.stat().st_size / (1024 * 1024)
        except:
            return 0.0
    
    def cleanup_intermediate_checkpoints(self, dry_run: bool = False) -> Dict[str, Any]:
        """
        Delete intermediate checkpoint files, keeping only best and last.
        
        Args:
            dry_run: If True, only simulate cleanup without deleting
            
        Returns:
            Dictionary with cleanup statistics
        """
        cleanup_start = datetime.now()
        
        # Find files to delete
        to_delete = self.find_intermediate_checkpoints()
        
        # Find files we're keeping
        kept_files = []
        for file_path in self.output_dir.glob('*.pth'):
            if self.should_keep_file(file_path):
                kept_files.append(file_path)
        
        # Calculate storage impact
        total_freed = 0.0
        deleted_files = []
        
        for file_path in to_delete:
            file_size = self.get_file_size_mb(file_path)
            total_freed += file_size
            
            if not dry_run:
                try:
                    file_path.unlink()
                    deleted_files.append({
                        'filename': file_path.name,
                        'size_mb': file_size
                    })
                except Exception as e:
                    print(f"⚠ Warning: Could not delete {file_path.name}: {e}")
            else:
                deleted_files.append({
                    'filename': file_path.name,
                    'size_mb': file_size
                })
        
        # Update stats
        self.cleanup_stats = {
            'deleted_count': len(deleted_files),
            'deleted_files': deleted_files,
            'kept_count': len(kept_files),
            'kept_files': [{'filename': f.name, 'size_mb': self.get_file_size_mb(f)} for f in kept_files],
            'storage_freed_mb': round(total_freed, 2),
            'cleanup_time': cleanup_start.isoformat(),
            'dry_run': dry_run
        }
        
        return self.cleanup_stats
    
    def get_cleanup_summary(self) -> Dict[str, Any]:
        """
        Get human-readable cleanup summary for logging.
        
        Returns:
            Summary dictionary suitable for MLflow logging
        """
        stats = self.cleanup_stats
        
        summary = {
            'checkpoint_cleanup/deleted_count': stats['deleted_count'],
            'checkpoint_cleanup/kept_count': stats['kept_count'],
            'checkpoint_cleanup/storage_freed_mb': stats['storage_freed_mb'],
            'checkpoint_cleanup/timestamp': stats['cleanup_time']
        }
        
        return summary
    
    def print_cleanup_report(self):
        """Print detailed cleanup report to console"""
        stats = self.cleanup_stats
        
        print("\n" + "=" * 80)
        print("Checkpoint Cleanup Report")
        print("=" * 80)
        
        if stats['dry_run']:
            print("⚠ DRY RUN - No files were actually deleted")
        
        print(f"\n📁 Output Directory: {self.output_dir}")
        print(f"🗑️  Deleted: {stats['deleted_count']} checkpoint(s)")
        print(f"✅ Kept: {stats['kept_count']} checkpoint(s)")
        print(f"💾 Storage Freed: {stats['storage_freed_mb']:.2f} MB")
        
        if stats['deleted_files']:
            print("\nDeleted Files:")
            for file_info in stats['deleted_files']:
                print(f"  - {file_info['filename']} ({file_info['size_mb']:.2f} MB)")
        
        if stats['kept_files']:
            print("\nKept Files:")
            for file_info in stats['kept_files']:
                print(f"  ✓ {file_info['filename']} ({file_info['size_mb']:.2f} MB)")
        
        print("=" * 80)
    
    @staticmethod
    def estimate_storage_saved(num_epochs: int, checkpoint_size_mb: float = 87.0) -> Dict[str, float]:
        """
        Estimate storage savings from cleanup.
        
        Args:
            num_epochs: Number of training epochs
            checkpoint_size_mb: Average checkpoint file size in MB
            
        Returns:
            Dictionary with storage estimates
        """
        # Assume checkpoint saved every epoch + best + last
        total_checkpoints = num_epochs + 2  # All epoch checkpoints + best + last
        after_cleanup = 2  # Only best + last
        
        storage_before = total_checkpoints * checkpoint_size_mb
        storage_after = after_cleanup * checkpoint_size_mb
        storage_saved = storage_before - storage_after
        savings_percent = (storage_saved / storage_before) * 100 if storage_before > 0 else 0
        
        return {
            'before_mb': round(storage_before, 2),
            'after_mb': round(storage_after, 2),
            'saved_mb': round(storage_saved, 2),
            'savings_percent': round(savings_percent, 1)
        }


# Convenience function for training script integration
def cleanup_checkpoints(
    output_dir: Path,
    keep_patterns: Optional[List[str]] = None,
    dry_run: bool = False,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Clean up intermediate checkpoints in output directory.
    
    Args:
        output_dir: Training output directory
        keep_patterns: Patterns to keep (default: ['best.pth', 'last.pth'])
        dry_run: If True, simulate without deleting
        verbose: If True, print cleanup report
        
    Returns:
        Cleanup statistics dictionary
    """
    manager = CheckpointManager(output_dir, keep_patterns)
    stats = manager.cleanup_intermediate_checkpoints(dry_run=dry_run)
    
    if verbose:
        manager.print_cleanup_report()
    
    return stats

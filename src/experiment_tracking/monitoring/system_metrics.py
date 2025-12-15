"""
System Metrics Logger for MLflow

Tracks hardware and system metrics during training:
- CPU usage (per core and overall)
- GPU usage (utilization, memory, temperature)
- System memory (RAM)
- Disk I/O and usage
- Network I/O (optional)

Logs metrics periodically to MLflow for performance monitoring.
"""

import psutil
import time
import threading
from typing import Optional, Dict, Any, Callable
from pathlib import Path


class SystemMetricsLogger:
    """
    Logs system metrics to MLflow during training
    
    Monitors:
    - CPU: usage per core, overall, frequency
    - Memory: RAM usage, available, swap
    - Disk: I/O operations, usage
    - GPU: utilization, memory, temperature (if available)
    """
    
    def __init__(
        self,
        log_callback: Callable[[Dict[str, float], int], None],
        interval: int = 60,
        enable_gpu: bool = True,
        enable_disk: bool = True,
        enable_network: bool = False
    ):
        """
        Initialize System Metrics Logger
        
        Args:
            log_callback: Function to call with metrics dict and step
            interval: Logging interval in seconds
            enable_gpu: Whether to monitor GPU metrics
            enable_disk: Whether to monitor disk metrics
            enable_network: Whether to monitor network metrics
        """
        self.log_callback = log_callback
        self.interval = interval
        self.enable_gpu = enable_gpu
        self.enable_disk = enable_disk
        self.enable_network = enable_network
        
        self._running = False
        self._thread = None
        self._step = 0
        
        # Try to import GPU monitoring
        self.gpu_available = False
        if enable_gpu:
            try:
                # Try new package first (nvidia-ml-py)
                try:
                    import nvidia_ml_py as pynvml
                except ImportError:
                    # Fall back to old package (pynvml - deprecated)
                    import pynvml
                
                pynvml.nvmlInit()
                self.pynvml = pynvml
                self.gpu_count = pynvml.nvmlDeviceGetCount()
                self.gpu_handles = [
                    pynvml.nvmlDeviceGetHandleByIndex(i)
                    for i in range(self.gpu_count)
                ]
                self.gpu_available = True
                print(f"✓ GPU monitoring enabled ({self.gpu_count} GPUs detected)")
            except Exception as e:
                print(f"⚠ GPU monitoring unavailable: {e}")
                self.gpu_available = False
    
    def start(self):
        """Start monitoring system metrics"""
        if self._running:
            print("⚠ System metrics logger already running")
            return
        
        self._running = True
        self._step = 0
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        
        print(f"✓ System metrics logging started (interval: {self.interval}s)")
    
    def stop(self):
        """Stop monitoring system metrics"""
        if not self._running:
            return
        
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        
        # Cleanup GPU monitoring
        if self.gpu_available:
            try:
                self.pynvml.nvmlShutdown()
            except:
                pass
        
        print("✓ System metrics logging stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self._running:
            try:
                metrics = self._collect_metrics()
                self.log_callback(metrics, self._step)
                self._step += 1
            except Exception as e:
                print(f"⚠ Error collecting system metrics: {e}")
            
            time.sleep(self.interval)
    
    def _collect_metrics(self) -> Dict[str, float]:
        """Collect all system metrics"""
        metrics = {}
        
        # CPU metrics
        metrics.update(self._get_cpu_metrics())
        
        # Memory metrics
        metrics.update(self._get_memory_metrics())
        
        # Disk metrics
        if self.enable_disk:
            metrics.update(self._get_disk_metrics())
        
        # GPU metrics
        if self.gpu_available:
            metrics.update(self._get_gpu_metrics())
        
        # Network metrics
        if self.enable_network:
            metrics.update(self._get_network_metrics())
        
        return metrics
    
    def _get_cpu_metrics(self) -> Dict[str, float]:
        """Get CPU usage metrics"""
        metrics = {}
        
        # Overall CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        metrics['system/cpu/usage_percent'] = cpu_percent
        
        # Per-core usage
        per_core = psutil.cpu_percent(interval=1, percpu=True)
        for i, usage in enumerate(per_core):
            metrics[f'system/cpu/core_{i}_percent'] = usage
        
        # CPU frequency
        try:
            freq = psutil.cpu_freq()
            if freq:
                metrics['system/cpu/frequency_mhz'] = freq.current
        except:
            pass
        
        # Load average (Unix only)
        try:
            load_avg = psutil.getloadavg()
            metrics['system/cpu/load_avg_1min'] = load_avg[0]
            metrics['system/cpu/load_avg_5min'] = load_avg[1]
            metrics['system/cpu/load_avg_15min'] = load_avg[2]
        except:
            pass
        
        return metrics
    
    def _get_memory_metrics(self) -> Dict[str, float]:
        """Get memory usage metrics"""
        metrics = {}
        
        # Virtual memory (RAM)
        vm = psutil.virtual_memory()
        metrics['system/memory/total_gb'] = vm.total / (1024 ** 3)
        metrics['system/memory/available_gb'] = vm.available / (1024 ** 3)
        metrics['system/memory/used_gb'] = vm.used / (1024 ** 3)
        metrics['system/memory/usage_percent'] = vm.percent
        
        # Swap memory
        swap = psutil.swap_memory()
        metrics['system/memory/swap_total_gb'] = swap.total / (1024 ** 3)
        metrics['system/memory/swap_used_gb'] = swap.used / (1024 ** 3)
        metrics['system/memory/swap_percent'] = swap.percent
        
        return metrics
    
    def _get_disk_metrics(self) -> Dict[str, float]:
        """Get disk usage and I/O metrics"""
        metrics = {}
        
        # Disk usage for root partition
        try:
            disk_usage = psutil.disk_usage('/')
            metrics['system/disk/total_gb'] = disk_usage.total / (1024 ** 3)
            metrics['system/disk/used_gb'] = disk_usage.used / (1024 ** 3)
            metrics['system/disk/free_gb'] = disk_usage.free / (1024 ** 3)
            metrics['system/disk/usage_percent'] = disk_usage.percent
        except:
            pass
        
        # Disk I/O counters
        try:
            disk_io = psutil.disk_io_counters()
            if disk_io:
                metrics['system/disk/read_mb'] = disk_io.read_bytes / (1024 ** 2)
                metrics['system/disk/write_mb'] = disk_io.write_bytes / (1024 ** 2)
                metrics['system/disk/read_count'] = disk_io.read_count
                metrics['system/disk/write_count'] = disk_io.write_count
        except:
            pass
        
        return metrics
    
    def _get_gpu_metrics(self) -> Dict[str, float]:
        """Get GPU metrics using NVML"""
        metrics = {}
        
        if not self.gpu_available:
            return metrics
        
        try:
            for i, handle in enumerate(self.gpu_handles):
                # GPU utilization
                util = self.pynvml.nvmlDeviceGetUtilizationRates(handle)
                metrics[f'system/gpu_{i}/utilization_percent'] = util.gpu
                metrics[f'system/gpu_{i}/memory_utilization_percent'] = util.memory
                
                # GPU memory
                mem_info = self.pynvml.nvmlDeviceGetMemoryInfo(handle)
                metrics[f'system/gpu_{i}/memory_total_gb'] = mem_info.total / (1024 ** 3)
                metrics[f'system/gpu_{i}/memory_used_gb'] = mem_info.used / (1024 ** 3)
                metrics[f'system/gpu_{i}/memory_free_gb'] = mem_info.free / (1024 ** 3)
                metrics[f'system/gpu_{i}/memory_usage_percent'] = (mem_info.used / mem_info.total) * 100
                
                # GPU temperature
                try:
                    temp = self.pynvml.nvmlDeviceGetTemperature(
                        handle,
                        self.pynvml.NVML_TEMPERATURE_GPU
                    )
                    metrics[f'system/gpu_{i}/temperature_c'] = temp
                except:
                    pass
                
                # GPU power
                try:
                    power = self.pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
                    metrics[f'system/gpu_{i}/power_watts'] = power
                except:
                    pass
                
                # GPU clock speeds
                try:
                    sm_clock = self.pynvml.nvmlDeviceGetClockInfo(
                        handle,
                        self.pynvml.NVML_CLOCK_SM
                    )
                    mem_clock = self.pynvml.nvmlDeviceGetClockInfo(
                        handle,
                        self.pynvml.NVML_CLOCK_MEM
                    )
                    metrics[f'system/gpu_{i}/sm_clock_mhz'] = sm_clock
                    metrics[f'system/gpu_{i}/mem_clock_mhz'] = mem_clock
                except:
                    pass
        
        except Exception as e:
            print(f"⚠ Error collecting GPU metrics: {e}")
        
        return metrics
    
    def _get_network_metrics(self) -> Dict[str, float]:
        """Get network I/O metrics"""
        metrics = {}
        
        try:
            net_io = psutil.net_io_counters()
            if net_io:
                metrics['system/network/bytes_sent_mb'] = net_io.bytes_sent / (1024 ** 2)
                metrics['system/network/bytes_recv_mb'] = net_io.bytes_recv / (1024 ** 2)
                metrics['system/network/packets_sent'] = net_io.packets_sent
                metrics['system/network/packets_recv'] = net_io.packets_recv
        except:
            pass
        
        return metrics
    
    def log_snapshot(self, step: Optional[int] = None):
        """
        Log a single snapshot of system metrics
        
        Args:
            step: Optional step number for logging
        """
        try:
            metrics = self._collect_metrics()
            if step is None:
                step = self._step
                self._step += 1
            self.log_callback(metrics, step)
        except Exception as e:
            print(f"⚠ Error logging system metrics snapshot: {e}")


# Convenience function for MLflow integration
def create_mlflow_system_logger(
    mlflow_tracker,
    interval: int = 60,
    enable_gpu: bool = True,
    enable_disk: bool = True,
    enable_network: bool = False
) -> SystemMetricsLogger:
    """
    Create a system metrics logger integrated with MLflow
    
    Args:
        mlflow_tracker: MLflowTracker instance (or None to use mlflow directly)
        interval: Logging interval in seconds
        enable_gpu: Whether to monitor GPU
        enable_disk: Whether to monitor disk
        enable_network: Whether to monitor network
        
    Returns:
        SystemMetricsLogger instance
    """
    def log_callback(metrics: Dict[str, float], step: int):
        """Callback to log metrics to MLflow"""
        try:
            # Use mlflow directly instead of tracker
            import mlflow
            if mlflow.active_run():
                mlflow.log_metrics(metrics, step=step)
        except Exception as e:
            print(f"⚠ Error logging to MLflow: {e}")
    
    return SystemMetricsLogger(
        log_callback=log_callback,
        interval=interval,
        enable_gpu=enable_gpu,
        enable_disk=enable_disk,
        enable_network=enable_network
    )

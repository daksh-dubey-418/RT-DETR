"""
Training Safety Gates

Automated validation and monitoring for RT-DETR training pipeline.
Provides three critical gates:
- Data Sanity Gate: Pre-training dataset validation
- Loss Explosion Gate: Runtime training stability monitoring
- Performance Regression Gate: Post-training performance validation
"""

from .base_gate import BaseGate
from .gate_result import GateResult
from .gate_config import (
    GateConfig,
    DataSanityConfig,
    LossExplosionConfig,
    PerformanceRegressionConfig
)
from .data_sanity_gate import DataSanityGate
from .loss_explosion_gate import LossExplosionGate
from .performance_regression_gate import PerformanceRegressionGate

__all__ = [
    'BaseGate',
    'GateResult',
    'GateConfig',
    'DataSanityConfig',
    'LossExplosionConfig',
    'PerformanceRegressionConfig',
    'DataSanityGate',
    'LossExplosionGate',
    'PerformanceRegressionGate',
]

__version__ = '1.0.0'

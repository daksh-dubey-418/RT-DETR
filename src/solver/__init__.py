"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from ._solver import BaseSolver
from .clas_solver import ClasSolver
from .det_solver import DetSolver
from .mlflow_solver import MLflowDetSolver
from .organized_mlflow_solver import OrganizedMLflowDetSolver
# DISABLED: enhanced_mlflow_solver uses deleted mlflow_tracker.py
# from .enhanced_mlflow_solver import EnhancedMLflowDetSolver


from typing import Dict 

TASKS :Dict[str, BaseSolver] = {
    'classification': ClasSolver,
    'detection': DetSolver,
    'mlflow_detection': MLflowDetSolver,
    'organized_mlflow_detection': OrganizedMLflowDetSolver,  # NEW: Organized metrics
    # DISABLED: uses old mlflow integration
    # 'enhanced_mlflow_detection': EnhancedMLflowDetSolver,
}
"""
Loss Explosion Gate

Runtime training stability monitoring to detect divergence and numerical issues.
"""

import math
import time
from typing import Optional, List
import torch

from .base_gate import BaseGate
from .gate_result import GateResult
from .gate_config import GateConfig


class LossExplosionGate(BaseGate):
    """Runtime training stability monitoring gate"""
    
    def __init__(
        self,
        config: GateConfig,
        mlflow_tracker: Optional[any] = None
    ):
        super().__init__(config, mlflow_tracker)
        self.loss_history: List[float] = []
        self.gradient_history: List[float] = []
        self.initial_loss: Optional[float] = None
        self.consecutive_increases: int = 0
        self.consecutive_gradient_explosions: int = 0
        self.last_loss: Optional[float] = None
    
    def validate(self, **kwargs) -> GateResult:
        """Not used for Loss Explosion Gate - use check_loss and check_gradients instead"""
        raise NotImplementedError(
            "Use check_loss() and check_gradients() methods for Loss Explosion Gate"
        )
    
    def check_loss(
        self,
        loss: float,
        epoch: int,
        step: int
    ) -> GateResult:
        """
        Check loss value for anomalies
        
        Args:
            loss: Current loss value
            epoch: Current epoch
            step: Current training step
            
        Returns:
            GateResult indicating if training should continue
        """
        start_time = time.time()
        
        config = self.config.loss_explosion
        diagnostics = {
            'loss': loss,
            'epoch': epoch,
            'step': step
        }
        metrics = {
            'current_loss': float(loss)
        }
        
        # Set initial loss on first check
        if self.initial_loss is None:
            self.initial_loss = loss
            diagnostics['initial_loss'] = loss
            metrics['initial_loss'] = float(loss)
        
        # Add to history (keep last 100 values)
        self.loss_history.append(loss)
        if len(self.loss_history) > 100:
            self.loss_history.pop(0)
        
        # 1. Check for NaN
        if config.check_nan and (math.isnan(loss) or math.isinf(loss)):
            execution_time = time.time() - start_time
            
            diagnostics['failure_type'] = 'nan_or_inf'
            diagnostics['loss_history'] = self.loss_history[-10:]
            
            return self._create_result(
                passed=False,
                message=f"NaN or Inf loss detected at epoch {epoch}, step {step}",
                execution_time=execution_time,
                diagnostics=diagnostics,
                metrics=metrics,
                failure_reason="Loss is NaN or Inf - training has diverged"
            )
        
        # 2. Check for loss explosion (> threshold * initial_loss)
        if self.initial_loss is not None and loss > config.loss_explosion_threshold * self.initial_loss:
            execution_time = time.time() - start_time
            
            explosion_ratio = loss / self.initial_loss
            diagnostics['failure_type'] = 'loss_explosion'
            diagnostics['initial_loss'] = self.initial_loss
            diagnostics['explosion_ratio'] = explosion_ratio
            diagnostics['threshold'] = config.loss_explosion_threshold
            diagnostics['loss_history'] = self.loss_history[-10:]
            
            metrics['explosion_ratio'] = float(explosion_ratio)
            
            return self._create_result(
                passed=False,
                message=f"Loss explosion detected: {loss:.4f} is {explosion_ratio:.1f}x initial loss {self.initial_loss:.4f}",
                execution_time=execution_time,
                diagnostics=diagnostics,
                metrics=metrics,
                failure_reason=f"Loss exploded to {explosion_ratio:.1f}x initial value (threshold: {config.loss_explosion_threshold}x)"
            )
        
        # 3. Check for consecutive increases (divergence)
        if self.last_loss is not None:
            if loss > self.last_loss:
                self.consecutive_increases += 1
            else:
                self.consecutive_increases = 0
            
            diagnostics['consecutive_increases'] = self.consecutive_increases
            metrics['consecutive_increases'] = float(self.consecutive_increases)
            
            if self.consecutive_increases >= config.consecutive_increase_threshold:
                execution_time = time.time() - start_time
                
                diagnostics['failure_type'] = 'divergence'
                diagnostics['threshold'] = config.consecutive_increase_threshold
                diagnostics['loss_history'] = self.loss_history[-10:]
                
                return self._create_result(
                    passed=False,
                    message=f"Loss divergence detected: loss increased for {self.consecutive_increases} consecutive checks",
                    execution_time=execution_time,
                    diagnostics=diagnostics,
                    metrics=metrics,
                    failure_reason=f"Loss increased for {self.consecutive_increases} consecutive checks (threshold: {config.consecutive_increase_threshold})"
                )
        
        self.last_loss = loss
        
        # All checks passed
        execution_time = time.time() - start_time
        
        return self._create_result(
            passed=True,
            message=f"Loss check passed at epoch {epoch}, step {step}",
            execution_time=execution_time,
            diagnostics=diagnostics,
            metrics=metrics
        )
    
    def check_gradients(
        self,
        model: torch.nn.Module,
        epoch: int,
        step: int
    ) -> GateResult:
        """
        Check gradient magnitudes for explosion
        
        Args:
            model: PyTorch model
            epoch: Current epoch
            step: Current training step
            
        Returns:
            GateResult indicating if training should continue
        """
        start_time = time.time()
        
        config = self.config.loss_explosion
        
        # Calculate gradient norm
        max_grad_norm = self._calculate_gradient_norm(model)
        
        diagnostics = {
            'max_gradient_norm': max_grad_norm,
            'epoch': epoch,
            'step': step
        }
        metrics = {
            'max_gradient_norm': float(max_grad_norm)
        }
        
        # Add to history (keep last 100 values)
        self.gradient_history.append(max_grad_norm)
        if len(self.gradient_history) > 100:
            self.gradient_history.pop(0)
        
        # Check for gradient explosion
        if max_grad_norm > config.gradient_explosion_threshold:
            self.consecutive_gradient_explosions += 1
            
            diagnostics['consecutive_gradient_explosions'] = self.consecutive_gradient_explosions
            diagnostics['threshold'] = config.gradient_explosion_threshold
            diagnostics['gradient_history'] = self.gradient_history[-10:]
            
            metrics['consecutive_gradient_explosions'] = float(self.consecutive_gradient_explosions)
            
            # Fail if consecutive explosions exceed threshold
            if self.consecutive_gradient_explosions >= config.consecutive_gradient_explosions:
                execution_time = time.time() - start_time
                
                diagnostics['failure_type'] = 'gradient_explosion'
                
                return self._create_result(
                    passed=False,
                    message=f"Gradient explosion detected: norm {max_grad_norm:.2f} > {config.gradient_explosion_threshold} for {self.consecutive_gradient_explosions} consecutive checks",
                    execution_time=execution_time,
                    diagnostics=diagnostics,
                    metrics=metrics,
                    failure_reason=f"Gradient norm {max_grad_norm:.2f} exceeded threshold {config.gradient_explosion_threshold} for {self.consecutive_gradient_explosions} consecutive checks"
                )
        else:
            self.consecutive_gradient_explosions = 0
        
        # All checks passed
        execution_time = time.time() - start_time
        
        return self._create_result(
            passed=True,
            message=f"Gradient check passed at epoch {epoch}, step {step}",
            execution_time=execution_time,
            diagnostics=diagnostics,
            metrics=metrics
        )
    
    def _calculate_gradient_norm(self, model: torch.nn.Module) -> float:
        """
        Calculate maximum gradient norm across all parameters
        
        Args:
            model: PyTorch model
            
        Returns:
            Maximum gradient norm
        """
        max_norm = 0.0
        
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                max_norm = max(max_norm, param_norm)
        
        return max_norm
    
    def reset(self):
        """Reset gate state for new training run"""
        self.loss_history = []
        self.gradient_history = []
        self.initial_loss = None
        self.consecutive_increases = 0
        self.consecutive_gradient_explosions = 0
        self.last_loss = None

"""
Model Signature Generator for MLflow

Generates input/output signatures for ONNX models to enable:
- Schema validation
- Input/output documentation
- Type checking
- Better model serving
"""

import numpy as np
from typing import Dict, Tuple, Optional
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec
import onnx


class SignatureGenerator:
    """Generate MLflow model signatures for ONNX models"""
    
    @staticmethod
    def generate_rtdetr_signature(
        input_size: int = 640,
        num_classes: int = 1,
        max_detections: int = 100
    ) -> ModelSignature:
        """
        Generate signature for RT-DETR object detection model
        
        Args:
            input_size: Input image size (e.g., 640)
            num_classes: Number of detection classes
            max_detections: Maximum number of detections
            
        Returns:
            ModelSignature with input/output schemas
        """
        # Input schema: [batch_size, channels, height, width]
        input_schema = Schema([
            TensorSpec(
                type=np.dtype(np.float32),  # Changed from 'dtype' to 'type'
                shape=(-1, 3, input_size, input_size),
                name="images"
            )
        ])
        
        # Output schema for RT-DETR
        # Typically returns: boxes, scores, labels
        output_schema = Schema([
            TensorSpec(
                type=np.dtype(np.float32),  # Changed from 'dtype' to 'type'
                shape=(-1, max_detections, 4),
                name="boxes"
            ),
            TensorSpec(
                type=np.dtype(np.float32),  # Changed from 'dtype' to 'type'
                shape=(-1, max_detections),
                name="scores"
            ),
            TensorSpec(
                type=np.dtype(np.int64),  # Changed from 'dtype' to 'type'
                shape=(-1, max_detections),
                name="labels"
            )
        ])
        
        return ModelSignature(inputs=input_schema, outputs=output_schema)
    
    @staticmethod
    def generate_from_onnx_model(
        onnx_model_path: str
    ) -> Optional[ModelSignature]:
        """
        Generate signature by inspecting ONNX model
        
        Args:
            onnx_model_path: Path to ONNX model file
            
        Returns:
            ModelSignature or None if inspection fails
        """
        try:
            model = onnx.load(onnx_model_path)
            
            # Extract input specs
            input_specs = []
            for input_tensor in model.graph.input:
                shape = [dim.dim_value if dim.dim_value > 0 else -1 
                        for dim in input_tensor.type.tensor_type.shape.dim]
                
                # Map ONNX types to numpy types
                onnx_type = input_tensor.type.tensor_type.elem_type
                dtype = SignatureGenerator._onnx_type_to_numpy(onnx_type)
                
                input_specs.append(TensorSpec(
                    type=dtype,  # Changed from 'dtype' to 'type'
                    shape=tuple(shape),
                    name=input_tensor.name
                ))
            
            # Extract output specs
            output_specs = []
            for output_tensor in model.graph.output:
                shape = [dim.dim_value if dim.dim_value > 0 else -1 
                        for dim in output_tensor.type.tensor_type.shape.dim]
                
                onnx_type = output_tensor.type.tensor_type.elem_type
                dtype = SignatureGenerator._onnx_type_to_numpy(onnx_type)
                
                output_specs.append(TensorSpec(
                    type=dtype,  # Changed from 'dtype' to 'type'
                    shape=tuple(shape),
                    name=output_tensor.name
                ))
            
            input_schema = Schema(input_specs)
            output_schema = Schema(output_specs)
            
            return ModelSignature(inputs=input_schema, outputs=output_schema)
            
        except Exception as e:
            print(f"⚠ Warning: Could not generate signature from ONNX model: {e}")
            return None
    
    @staticmethod
    def _onnx_type_to_numpy(onnx_type: int) -> np.dtype:
        """Map ONNX data type to numpy dtype"""
        type_map = {
            1: np.float32,   # FLOAT
            2: np.uint8,     # UINT8
            3: np.int8,      # INT8
            4: np.uint16,    # UINT16
            5: np.int16,     # INT16
            6: np.int32,     # INT32
            7: np.int64,     # INT64
            9: np.bool_,     # BOOL
            10: np.float16,  # FLOAT16
            11: np.float64,  # DOUBLE
        }
        return np.dtype(type_map.get(onnx_type, np.float32))
    
    @staticmethod
    def create_input_example(
        input_size: int = 640,
        batch_size: int = 1
    ) -> Dict[str, np.ndarray]:
        """
        Create example input for model signature inference
        
        Args:
            input_size: Input image size
            batch_size: Batch size
            
        Returns:
            Dictionary with example input
        """
        return {
            "images": np.random.randn(batch_size, 3, input_size, input_size).astype(np.float32)
        }

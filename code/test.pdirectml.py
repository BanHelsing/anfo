import torch
import torch_directml

# Initialize the DirectML device.
dml = torch_directml.device()
print("Detected device:", dml)

# Create tensors and transfer them explicitly to the GPU.
tensor_a = torch.tensor([10.0, 20.0, 30.0]).to(dml)
tensor_b = torch.tensor([1.0, 2.0, 3.0]).to(dml)

# Perform an arithmetic operation on the GPU.
result = tensor_a + tensor_b

print("Original tensors in video memory:")
print(tensor_a)
print(tensor_b)
print("Operation result:")
print(result)

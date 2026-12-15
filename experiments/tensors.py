import torch

#0D tensor (scalar)
scalar = torch.tensor(5)

#1D tesnor
vector = torch.tensor([1,2,3])

#2D tensor
matrix = torch.tensor([[1,2,3],
                       [4,5,6]])

#3D tensor
tensor_3d = torch.tensor([[[1,2],[3,4]],[[5,6],[7,8]]])

print("Scalar:", scalar)
print("Vector:", vector)
print("Matrix:", matrix)
print("3D Tensor:", tensor_3d)

print("\nDimensions:")

print(scalar.ndim)
print(vector.ndim)
print(matrix.ndim)
print(tensor_3d.ndim)

print("\nShapes:")

print(scalar.shape)
print(vector.shape)
print(matrix.shape)
print(tensor_3d.shape)

import torch

# Original tensor
A = torch.tensor([1, 2, 3, 4, 5, 6])

print("Original tensor:", A)
print("Original shape:", A.shape)

# Reshaping
B = A.reshape(2, 3)
C = A.reshape(3, 2)

print("\nReshape (2, 3):")
print(B)

print("\nReshape (3, 2):")
print(C)

# Automatic dimension calculation
print("\nAutomatic reshape:")
print(A.reshape(2, -1))

# Flattening
print("\nFlatten:")
print(B.flatten())

# Adding a dimension
print("\nUnsqueeze:")
print(A.unsqueeze(0))
print("Shape:", A.unsqueeze(0).shape)

# Removing a dimension
D = A.unsqueeze(0)

print("\nSqueeze:")
print(D.squeeze(0))

# Broadcasting
M1 = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

M2 = torch.tensor([10, 20, 30])

print("\nBroadcasting:")
print(M1 + M2)

# Total number of elements
print("\nTotal elements:", A.numel())
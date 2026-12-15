import torch

A = torch.tensor([[1,2],[3,4]])
B = torch.tensor([[5,6],[7,8]])

#arthemetics
print("Addition: ",A+B)
print("Subtraction: ",A-B)
print("Multiplication: ", A*B)
print("Division: ",A/B)
print("Scalar multiplication: ", A*2)

M1 = torch.tensor([[1,2,3],[4,5,6,]])
M2 = torch.tensor([[7,8,9],[10,11,12]])

#Element-wise multiplication:

print("\nElement-wise multiplication")
print(M1 * M2)

#matrix multiplication:
print("\nMatrix multiplication")
print(torch.matmul(M1,M2.T))

#Transpose
print("\nTranspose")
print(M1.T)

print("\nSum: ",A.sum())
print("\nMean: ",A.float().mean())
print("Maximum: ",A.max())
print("Minimum: ",A.min())

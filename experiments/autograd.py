import torch

#differentiation
x = torch.tensor(3.0, requires_grad=True)
y = x**2
y.backward()

print("Example 1")
print("Input x:", x.item())
print("Output y:", y.item())
print("Gradient dy/dx:", x.grad.item())

#grad is used to calculate the differentiation

#a polynomial differentiation

a = torch.tensor(4.0, requires_grad=True)

b = 3*a**2 + 2*a +1

b.backward()
print("\nExample 2")
print("Input:", a.item())
print("Output:", b.item())
print("Gradient:", a.grad.item())


# Example 3: Multiple variables

w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0, requires_grad=True)

y = w * x

y.backward()

print("\nExample 3")
print("Output:", y.item())
print("Gradient of w:", w.grad.item())
print("Gradient of x:", x.grad.item())
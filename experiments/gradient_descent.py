import torch

#training data
x = torch.tensor([1.,2.,3.,4.,5.])
y = torch.tensor([2.,4.,6.,8.,10.])

w = torch.tensor(0.0, requires_grad = True) #weights

#training

learning_rate = 0.01
epochs = 100

#trainig loop

for epoch in range(epochs):
    prediction = w*x

    loss = ((prediction-y)**2).mean()
    loss.backward()

     #Update weight
    with torch.no_grad():
        w -= learning_rate * w.grad

    # Reset gradient
    w.grad.zero_()

    # Print training progress
    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch: {epoch + 1}, "
            f"Weight: {w.item():.6f}, "
            f"Loss: {loss.item():.6f}"
        )

# Final trained weight
print("\nFinal weight:", w.item())

# Test the trained model
with torch.no_grad():
    result = w * 10

print("Input:", 10)
print("Predicted output:", result.item())
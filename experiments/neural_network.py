import torch
import torch.nn as nn

# Reproducible initialization
torch.manual_seed(42)

# Training data
X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

Y = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0],
    [11.0]
])


# Define neural network
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(1, 8)
        self.activation = nn.ReLU()
        self.output = nn.Linear(8, 1)

    def forward(self, x):

        x = self.hidden(x)
        x = self.activation(x)
        x = self.output(x)

        return x


# Create model
model = NeuralNetwork()

print("Model architecture:")
print(model)

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# Training settings
epochs = 1000

# Training loop
for epoch in range(epochs):

    prediction = model(X)

    loss = criterion(prediction, Y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch: {epoch + 1}, "
            f"Loss: {loss.item():.6f}"
        )


# Test trained model
model.eval()

test_input = torch.tensor([[6.0]])

with torch.no_grad():
    result = model(test_input)

print("\nTraining completed!")
print("Input:", test_input.item())
print("Expected output:", 13.0)
print("Predicted output:", result.item())

# Count parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_params)
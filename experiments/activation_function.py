import torch
import torch.nn.functional as F

# Input tensor
x = torch.tensor([
    -5.0, -2.0, -1.0, 0.0,
    1.0, 2.0, 5.0
])

print("Input tensor:")
print(x)

# 1. ReLU
relu_output = torch.relu(x)

print("\nReLU:")
print(relu_output)

# 2. Sigmoid
sigmoid_output = torch.sigmoid(x)

print("\nSigmoid:")
print(sigmoid_output)

# 3. Tanh
tanh_output = torch.tanh(x)

print("\nTanh:")
print(tanh_output)

# 4. GELU
gelu_output = F.gelu(x)

print("\nGELU:")
print(gelu_output)

# 5. Softmax
logits = torch.tensor([3.0, 2.0, 1.0, 0.0])

probabilities = torch.softmax(logits, dim=-1)

print("\nSoftmax:")
print(probabilities)

print("\nSum of probabilities:")
print(probabilities.sum().item())

# Simulate next-token prediction
words = ["Pizza", "Rice", "Apple", "Car"]

print("\nNext-token probabilities:")

for word, probability in zip(words, probabilities):

    print(
        f"{word}: {probability.item() * 100:.2f}%"
    )

# Find the most probable token
predicted_index = torch.argmax(probabilities).item()

print("\nMost probable next token:")
print(words[predicted_index])
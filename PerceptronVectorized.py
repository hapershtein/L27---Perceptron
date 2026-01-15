import numpy as np

# Training data with bias term x0 = 1
X = np.array([
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1]
])

# Targets (AND gate)
y = np.array([0, 0, 0, 1])

# Initialize weights
w = np.zeros(3)

# Learning rate
eta = 0.1

# Step function (vectorized)
def step(net):
    return (net >= 0).astype(int)

# Training
epochs = 10
for epoch in range(epochs):
    # Forward pass for all samples at once
    net = X @ w              # shape (4,)
    y_hat = step(net)        # shape (4,)

    # Error vector
    error = y - y_hat        # shape (4,)

    # Vectorized weight update
    # Each sample contributes: eta * error[i] * X[i]
    w += eta * (X.T @ error)

    print(f"Epoch {epoch + 1}, Weights: {w}")

# Final test
print("\nFinal weights:", w)
print("\nTesting AND gate:")
print("Predictions:", step(X @ w))

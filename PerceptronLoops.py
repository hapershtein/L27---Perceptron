import numpy as np
import matplotlib.pyplot as plt

# Training data: [x0, x1, x2] where x0 = bias = 1
X = np.array([
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1]
])

# Desired outputs (AND gate)
y = np.array([0, 0, 0, 1])

# Initialize weights
w = np.zeros(3)

# Learning rate
eta = 0.1

# Step activation function
def step(net):
    return 1 if net >= 0 else 0

# Training loop
epochs = 10
print("Starting Training...")
for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}")
    total_error = 0
    for i in range(len(X)):
        net = np.dot(w, X[i])
        net = round(net, 1)  # rounding for better readability
        y_hat = step(net)
        error = y[i] - y_hat
        total_error += abs(error)

        # Weight update
        w = w + eta * error * X[i]

        print(f"Input: {X[i]}, Target: {y[i]}, "
              f"Net: {net:.2f}, Output: {y_hat}, Weights: {w}, Error: {error}")
    if total_error == 0:
        print(f"Converged at Epoch {epoch+1}!")
        break
# Final weights
print("\nFinal weights:", w)

# Test the trained model
print("\nTesting AND gate:")
for i in range(len(X)):
    net = np.dot(w, X[i])
    print(f"Input {X[i][1:]}, Output:", step(net))

# -----------------------------
# Plot data points
# -----------------------------
for i in range(len(X)):
    if y[i] == 0:
        plt.scatter(X[i][1], X[i][2], marker='o')
    else:
        plt.scatter(X[i][1], X[i][2], marker='x')

# -----------------------------
# Decision boundary
# w0 + w1*x1 + w2*x2 = 0
# x2 = -(w0 + w1*x1) / w2
# -----------------------------
x1_vals = np.linspace(-0.2, 1.2, 100)

if w[2] != 0:
    x2_vals = -(w[0] + w[1] * x1_vals) / w[2]
    plt.plot(x1_vals, x2_vals)
else:
    # Vertical line case
    x1_boundary = -w[0] / w[1]
    plt.axvline(x=x1_boundary)

# Labels and grid
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Perceptron AND Gate Decision Boundary")
plt.grid(True)
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)

plt.show()

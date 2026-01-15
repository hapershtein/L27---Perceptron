# Perceptron

Small educational Perceptron implementations demonstrating the AND gate.

Files
- PerceptronLoops.py: Loop-based perceptron training with step-by-step prints and plotting.
- PerceptronVectorized.py: Vectorized perceptron training using NumPy operations.

Prerequisites
- Python 3.8 or newer
- Install required packages:

```
pip install -r requirements.txt
```

Usage
- Run the looped implementation:

```
python PerceptronLoops.py
```

- Run the vectorized implementation:

```
python PerceptronVectorized.py
```

Notes
- `PerceptronLoops.py` uses `matplotlib` to show the decision boundary plot; ensure a GUI backend is available on your system.
- The implementations are minimal and intended for learning; feel free to modify hyperparameters such as `epochs` and `eta` (learning rate).

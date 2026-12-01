# WHY: Inspect W's true type
import numpy as np

print("type(W):", type(W))
print("W keys:", W.keys() if hasattr(W, 'keys') else 'no keys')
print("W shape:", W.shape if hasattr(W, 'shape') else 'no shape')
# Try to list attributes
print("dir(W):", [x for x in dir(W) if not x.startswith('_')])

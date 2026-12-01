# WHY: Inspect the supplied source arrays (shapes, sparsity, values) to begin reverse-engineering the hand-built structure from weights only.
import numpy as np, os
try:
    print(type(W))
    print(W.keys() if hasattr(W, 'keys') else dir(W))
except Exception as e:
    print("no W global:", e)
print(os.listdir('/work') if os.path.exists('/work') else 'no /work')
print(os.getcwd(), os.listdir('.'))

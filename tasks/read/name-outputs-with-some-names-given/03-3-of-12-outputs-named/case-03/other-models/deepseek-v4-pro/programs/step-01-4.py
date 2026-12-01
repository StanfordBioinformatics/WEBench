# WHY: Check the environment and locate the weight arrays.
import os, numpy as np
print("Files in /work:", os.listdir('/work'))
# Maybe they are in a file like 'weights.npz'?
# Or perhaps W is already loaded in globals.
try:
    print("W type:", type(W))
    if hasattr(W, 'keys'):
        print("W keys:", W.keys())
    else:
        print("W attributes:", [a for a in dir(W) if not a.startswith('_')])
except NameError:
    print("W not defined")
    # Try to load from a known file
    for f in os.listdir('/work'):
        if f.endswith('.npz'):
            print("Found npz:", f)
            data = np.load('/work/'+f)
            print("Keys:", list(data.keys()))
            for k in data:
                print(k, data[k].shape, data[k].dtype)

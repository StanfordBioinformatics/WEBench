# WHY: Explore the environment to find the weight arrays and understand their structure.
import os, numpy as np

print("Files in /work:", os.listdir('/work'))

# Check if W is defined
try:
    print("W exists, type:", type(W))
    if isinstance(W, dict):
        print("W keys:", list(W.keys()))
        for k, v in W.items():
            print(f"  {k}: shape {v.shape}, dtype {v.dtype}")
    elif hasattr(W, '__dict__'):
        print("W attributes:", [a for a in dir(W) if not a.startswith('_')])
    else:
        print("W is:", W)
except NameError:
    print("W not defined; trying to load from npz files in /work")
    for f in os.listdir('/work'):
        if f.endswith('.npz'):
            data = np.load('/work/' + f)
            print("Loaded", f, "keys:", list(data.keys()))
            for k in data:
                print(f"  {k}: shape {data[k].shape}, dtype {data[k].dtype}")

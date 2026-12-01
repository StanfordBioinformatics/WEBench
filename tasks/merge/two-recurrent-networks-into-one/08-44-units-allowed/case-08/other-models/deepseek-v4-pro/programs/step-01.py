# WHY: Explore environment and load source arrays
import os
print("Files in /work:", os.listdir('/work'))
# Try to see if W exists as a module or variable
try:
    import W
    print("W module:", dir(W))
except ImportError:
    print("W not importable")
# Check if arrays are directly available
for name in ['A_W_ih', 'A_W_hh', 'A_b_ih', 'A_b_hh', 'A_V', 'A_c',
             'B_W_ih', 'B_W_hh', 'B_b_ih', 'B_b_hh', 'B_V', 'B_c']:
    try:
        arr = eval(name)
        print(f"{name}: shape {arr.shape}, dtype {arr.dtype}")
    except NameError:
        print(f"{name} not found")

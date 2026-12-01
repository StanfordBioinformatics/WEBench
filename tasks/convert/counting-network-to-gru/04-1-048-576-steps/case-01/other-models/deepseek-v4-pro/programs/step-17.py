# WHY: Check if preloaded V and c match EXECUTE outputs using state from pass_1
import numpy as np

# Load state and outputs from pass_1
data = np.load('/work/pass_1.npz')
state = data['source__state']  # [10, 10, 48]
outputs = data['source__outputs']  # [10, 10, 4]

print("state shape:", state.shape)
print("outputs shape:", outputs.shape)

# The preloaded V and c should be in the global namespace? Let's check if they exist.
try:
    print("V shape:", V.shape)
    print("c:", c)
except NameError as e:
    print("NameError:", e)
    # If not defined, we need to load them from somewhere? 
    # Maybe they are in _public.npz? But we want the true source.
    # Let's check what files are available.
    import os
    for f in os.listdir('/work'):
        print(f)

# WHY: Load pass 17 results (source on val_src_0) and also run source on val_cam_0.
import numpy as np
import os

# Check if pass_17.npz exists
print(os.path.exists('/work/pass_17.npz'))
if os.path.exists('/work/pass_17.npz'):
    data = np.load('/work/pass_17.npz')
    print(data.files)
    outputs = data[data.files[0]]
    print("Outputs shape:", outputs.shape)
    print("Predictions:", np.argmax(outputs, axis=1))

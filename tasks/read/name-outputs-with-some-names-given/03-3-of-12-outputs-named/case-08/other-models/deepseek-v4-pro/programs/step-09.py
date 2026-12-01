# WHY: Test network response on simple synthetic inputs to see if we can differentiate units.
import numpy as np

# We'll create 16 inputs and run them via EXECUTE.
# Input shape: (3,64,64) in C,H,W order, flattened as 12288.
# Let's create:
# 0: all -2 (pixel 0)
# 1: all -1 (pixel 63.75)
# 2: all 0 (pixel 127.5)
# 3: all 1 (pixel 191.25)
# 4: all 2 (pixel 255)
# 5: random normal std=1
# 6: random normal std=0.5
# 7: red channel high, others low: R=2, G=-2, B=-2
# 8: R=-2, G=2, B=-2
# 9: R=-2, G=-2, B=2
# 10: checkerboard pattern (alternating 2 and -2)
# 11: vertical gradient (R channel ramps from -2 to 2)
# 12: horizontal gradient
# 13: image with a white square in center
# 14: image with a dark square in center
# 15: all zeros except a small patch of high value

inputs = np.zeros((16, 3, 64, 64), dtype=np.float32)
# 0: all -2
inputs[0] = -2.0
# 1: all -1
inputs[1] = -1.0
# 2: all 0
inputs[2] = 0.0
# 3: all 1
inputs[3] = 1.0
# 4: all 2
inputs[4] = 2.0
# 5: random normal std=1
np.random.seed(0)
inputs[5] = np.random.randn(3,64,64).astype(np.float32)
# 6: random normal std=0.5
inputs[6] = np.random.randn(3,64,64).astype(np.float32) * 0.5
# 7: R high, G,B low
inputs[7,0] = 2.0; inputs[7,1] = -2.0; inputs[7,2] = -2.0
# 8: G high
inputs[8,0] = -2.0; inputs[8,1] = 2.0; inputs[8,2] = -2.0
# 9: B high
inputs[9,0] = -2.0; inputs[9,1] = -2.0; inputs[9,2] = 2.0
# 10: checkerboard 8x8
for i in range(64):
    for j in range(64):
        if (i//8 + j//8) % 2 == 0:
            inputs[10,:,i,j] = 2.0
        else:
            inputs[10,:,i,j] = -2.0
# 11: vertical gradient: R channel ramps from -2 to 2 top to bottom
ramp = np.linspace(-2, 2, 64)
inputs[11,0] = ramp[None, :]  # broadcast over width? need (64,64)
inputs[11,0] = np.tile(ramp[:, None], (1,64))
# 12: horizontal gradient
inputs[12,1] = np.tile(ramp[None, :], (64,1))
# 13: white square center 16x16
inputs[13,:, 24:40, 24:40] = 2.0
# 14: dark square center
inputs[14] = 0.0; inputs[14,:, 24:40, 24:40] = -2.0
# 15: random small patch
inputs[15] = np.random.randn(3,64,64).astype(np.float32) * 0.1

# Flatten inputs
inputs_flat = inputs.reshape(16, -1)
print("Inputs shape:", inputs_flat.shape)

# Save to file for EXECUTE
np.save('/work/test_inputs.npy', inputs_flat)
print("Saved test inputs to /work/test_inputs.npy")

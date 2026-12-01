# WHY: Create spatial probe inputs to map unit receptive fields.
import numpy as np

def make_probe(center_y, center_x, size=8, color=2.0, channel=None):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    y0 = max(0, center_y - size//2)
    y1 = min(64, center_y + size//2)
    x0 = max(0, center_x - size//2)
    x1 = min(64, center_x + size//2)
    if channel is None:
        img[:, y0:y1, x0:x1] = color
    else:
        img[channel, y0:y1, x0:x1] = color
    return img

# 16 positions on a 4x4 grid
positions = []
for i in range(4):
    for j in range(4):
        y = 8 + i * 16
        x = 8 + j * 16
        positions.append((y, x))

inputs = []
for (y,x) in positions:
    inputs.append(make_probe(y, x, size=12, color=2.0))  # white square
# Flatten
inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/spatial_probe_white.npy', inputs)
print("Saved spatial probe (white)")

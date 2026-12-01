# WHY: Generate 16 random blob images as starting points for optimization.
import numpy as np

def random_blob():
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg_color = np.random.uniform(-2, 2, 3).astype(np.float32)
    img[:] = bg_color[:, None, None]
    n_blobs = np.random.randint(1, 5)
    for _ in range(n_blobs):
        color = np.random.uniform(-2, 2, 3).astype(np.float32)
        cy = np.random.uniform(0, 64)
        cx = np.random.uniform(0, 64)
        ry = np.random.uniform(5, 30)
        rx = np.random.uniform(5, 30)
        # add texture
        blob = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, blob] = color[ch]
    # add some noise
    noise = np.random.randn(3, 64, 64).astype(np.float32) * 0.2
    img += noise
    return img

np.random.seed(123)
inputs = []
for _ in range(16):
    inputs.append(random_blob())
inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/rand_blobs.npy', inputs)
print("Saved 16 random blob inputs.")

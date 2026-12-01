# WHY: Arrange supplied inputs for validation and create fixed image transforms.
# This block performs no network computations and changes no weights.
import numpy as np
X = np.load("/work/cal.npy")
for k in range(4):
    np.save(f"/work/loo_batch_{k}.npy",X[4*k:4*k+4])
images = X.reshape(-1,8,8)
transforms = []
for axis, direction in [(2,-1),(2,1),(1,-1),(1,1)]:
    shifted = np.roll(images,direction,axis=axis)
    sl = [slice(None)]*3
    sl[axis] = 0 if direction==1 else -1
    shifted[tuple(sl)] = 0
    blended = np.round(16*(0.5*images+0.5*shifted))/16
    transforms.append(blended.reshape(-1,64))
for k, values in enumerate(transforms):
    np.save(f"/work/stress_{k}.npy",values)
print("Prepared four leave-one-out batches and four 16-image translation batches.")

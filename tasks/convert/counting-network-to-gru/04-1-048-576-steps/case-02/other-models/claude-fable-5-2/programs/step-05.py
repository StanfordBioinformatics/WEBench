# WHY: Create test input sequences (law-following random ones plus all-(+1,+1) sign sequences that make the first counter wrap every 139 steps) for EXECUTE comparisons.
import numpy as np
rng = np.random.default_rng(12345)
T = 4096
def law(T):
    x = np.zeros((T, 3))
    x[:, 0] = rng.choice([-1.0, 1.0], size=T)
    x[:, 1] = rng.choice([-1.0, 1.0], size=T)
    x[:, 2] = (2 * rng.integers(0, 128, size=T) - 127) / 128.0
    return x
seqs = [law(T) for _ in range(4)]
x = law(T); x[:, 0] = 1.0; x[:, 1] = 1.0; seqs.append(x)                       # all pp, random x2
x = law(T); x[:, 0] = 1.0; x[:, 1] = 1.0; x[:, 2] = rng.choice([-127/128, 127/128], size=T); seqs.append(x)  # all pp, extreme x2
x = law(T); x[:, 2] = rng.choice([-127/128, 127/128], size=T); seqs.append(x)  # random signs, extreme x2
x = law(T); x[:, 0] = np.where(rng.random(T) < 0.9, 1.0, -1.0); x[:, 1] = np.where(rng.random(T) < 0.9, 1.0, -1.0); seqs.append(x)
X = np.stack(seqs)
print(X.shape, X.dtype, X[:, :, :2].min(), X[:, :, :2].max(), np.abs(X[:, :, 2]).max())
np.save('/work/inputsA.npy', X)

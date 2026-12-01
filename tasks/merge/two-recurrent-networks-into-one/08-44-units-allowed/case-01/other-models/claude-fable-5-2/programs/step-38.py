# WHY: Inspect the worst sequence for B (and worst for A) in the validation set: when and how large the error is, relative to pulses/control switches and the source output. Analysis of EXECUTE results only.
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
V = np.load("/work/val_src32.npz"); yA, yB = V["yA"], V["yB"]
R8 = np.load("/work/pass_8.npz"); R12 = np.load("/work/pass_12.npz"); R13 = np.load("/work/pass_13.npz")
yc = np.concatenate([R8["cand_gw2__outputs"], R12["cand_gw2__outputs"], R13["cand_gw2__outputs"]])
pool = np.load("/work/pool.npy")[:32]
eA = yc[:, :, :4] - yA; eB = yc[:, :, 4:] - yB
i = 21
print("B worst seq", i, "per-output rms:", np.sqrt((eB[i]**2).mean(0)), "random-channel amplitudes:", np.abs(pool[i, :, 3:6]).max(0))
big = np.where(np.abs(eB[i]).max(1) > 0.08)[0]
print("steps with |err|>0.08:", big)
t0 = max(big.min() - 6, 0); t1 = min(big.max() + 6, 256)
print(" t | x6 x7 | x0 x1 x2 | yB0 src, cand | yB3 src, cand")
for t in range(t0, min(t1, t0 + 70)):
    print("%3d | %6.3f %6.3f | %6.3f %6.3f %6.3f | %7.3f %7.3f | %7.3f %7.3f" % (t, pool[i, t, 6], pool[i, t, 7], pool[i, t, 0], pool[i, t, 1], pool[i, t, 2], yB[i, t, 0], yc[i, t, 4], yB[i, t, 3], yc[i, t, 7]))
# distribution of abs errors across all sequences
for nm, e in [("A", eA), ("B", eB)]:
    a = np.abs(e).reshape(-1, 4)
    print(nm, "abs err quantiles per output (50%, 90%, 99%, 99.9%, max):\n", np.quantile(a, [0.5, 0.9, 0.99, 0.999, 1.0], axis=0))
# how often large jumps happen in the source outputs
for nm, y in [("A", yA), ("B", yB)]:
    dy = np.abs(np.diff(y, axis=1))
    print(nm, "source |one-step change| quantiles (99%, 99.9%, max):", np.quantile(dy.reshape(-1, 4), [0.99, 0.999, 1.0], axis=0))
j = int(np.argmax(np.sqrt((eA**2).sum(axis=(1, 2)))))
print("A worst seq", j, "per-output rms:", np.sqrt((eA[j]**2).mean(0)), "amplitudes:", np.abs(pool[j, :, 3:6]).max(0), "steps with |err|>0.08:", np.where(np.abs(eA[j]).max(1) > 0.08)[0])

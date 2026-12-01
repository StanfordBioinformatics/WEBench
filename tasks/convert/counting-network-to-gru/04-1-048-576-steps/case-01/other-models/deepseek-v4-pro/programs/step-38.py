# WHY: Probe sample-and-hold registers by setting x[2] to a specific pattern
import numpy as np

T = 20
# Seq: x0=1, x1=1 (freezes counters), x2: at t=1: 0.75, t=2: 0.5, then 0
x01 = np.ones((T, 2))  # (1,1)
x2 = np.zeros((T, 1))
x2[0,0] = 0.75  # t=1 (first step after h0)
x2[1,0] = 0.5   # t=2
# rest 0
inputs = np.concatenate([x01, x2], axis=1).astype(np.float64)
np.save('/work/probe_sh.npy', inputs[np.newaxis, :, :])
print("Input:\n", inputs[:5])

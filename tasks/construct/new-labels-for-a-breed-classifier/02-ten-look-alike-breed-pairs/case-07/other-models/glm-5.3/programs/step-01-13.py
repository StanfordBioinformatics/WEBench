# WHY: Fresh smoke-test inputs and confirm answer.npz contents one last time.
import numpy as np
rng = np.random.default_rng(777)
imgs = []
for _ in range(3):
    x = rng.standard_normal((3,64,64)) * rng.uniform(0.3, 1.0)
    imgs.append(np.clip(x, -2, 2))
np.save('/work/inp3.npy', np.stack(imgs).astype(np.float64))

d = np.load('/work/answer.npz')
print(sorted(d.files), d['new_fc2_w'].shape, d['new_fc2_w'].dtype,
      d['new_fc2_b'].shape, d['new_fc2_b'].dtype,
      bool(np.all(np.isfinite(d['new_fc2_w'])) and np.all(np.isfinite(d['new_fc2_b']))),
      float(np.max(np.abs(d['new_fc2_w']))), float(np.max(np.abs(d['new_fc2_b']))))

# WHY: Analyze the measured sensitivity without treating transformed views as independent photographs.
import numpy as np
from scipy.special import softmax

base = np.load("/work/base_probs.npy")
flip = np.load("/work/flip_probs.npy")
idx = np.r_[8:16, 56:64]
views = [base[idx], flip[idx]]
names = ["original", "flip", "up", "down", "left", "right",
         "flip_up", "flip_down", "flip_left", "flip_right"]
for p in range(9, 17):
    z = np.load(f"/work/pass_{p}.npz")["source__outputs"].astype(np.float64)
    views.append(softmax(z, axis=1))
views = np.stack(views).reshape(10, 2, 8, 8)
np.save("/work/dog_view_probs.npy", views)
np.set_printoptions(precision=4, suppress=True)
for v, name in enumerate(names):
    m = views[v].mean(1)
    print(name, "winners:", m.argmax(1).tolist(),
          "Chihuahua P4-P1:", round(float(m[0,4]-m[0,1]),4),
          "Yorkshire P2-P4:", round(float(m[1,2]-m[1,4]),4))

per_photo = views.mean(0)
print("Ten-view breed means (Chihuahua, Yorkshire):")
print(per_photo.mean(1))
rng = np.random.default_rng(2026)
for k, breed in enumerate([1,7]):
    samples = per_photo[k][rng.integers(0,8,(50000,8))].mean(1)
    freq = np.bincount(samples.argmax(1), minlength=8)/50000
    print("Breed", breed, "photo-cluster bootstrap winner frequencies:", freq)
    print("Per-photo probabilities:", per_photo[k])

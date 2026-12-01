# WHY: Measure output-head weight statistics only; no network inputs or activations are computed.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit breed                  bias      mean       norm      pos_frac    q10       q50       q90")
for j, name in enumerate(names):
    q = np.quantile(w[j], [0.1, 0.5, 0.9])
    print(f"{j:2d} {name:22s} {b[j]: .5f} {w[j].mean(): .5f} "
          f"{np.linalg.norm(w[j]): .5f} {(w[j] > 0).mean(): .4f} "
          f"{q[0]: .5f} {q[1]: .5f} {q[2]: .5f}")

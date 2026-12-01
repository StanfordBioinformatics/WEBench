# WHY: Describe uncertainty using the original photographs and pixel-preserving measurements, without fitting.
import numpy as np
from scipy.special import softmax

p = np.load("/work/all_24_view_probs.npy")
phase_z = np.concatenate([
    np.load("/work/pass_49.npz")["source__outputs"],
    np.load("/work/pass_50.npz")["source__outputs"]
])
phase = softmax(phase_z, axis=-1)
native = np.concatenate([p[:18], phase[None]], axis=0)
photo_means = native.mean(axis=0)
breed_means = photo_means.reshape(8,4,8).mean(axis=1)

print("Two-pixel shift breed means:")
print(np.round(phase.reshape(8,4,8).mean(axis=1),4))
print("All pixel-preserving view means:")
print(np.round(breed_means,4))

for j, preferred, alternative in [(0,1,0), (2,4,2), (3,5,3), (5,0,7)]:
    original_rows = p[0,4*j:4*j+4]
    native_rows = photo_means[4*j:4*j+4]
    print(f"Breed {j}, units {preferred} versus {alternative}:")
    print(" Original per-photo margins:",
          np.round(original_rows[:,preferred]-original_rows[:,alternative],4))
    print(" Native-view per-photo margins:",
          np.round(native_rows[:,preferred]-native_rows[:,alternative],4))
    print(" Native-view per-photo probabilities:", np.round(native_rows,4))

np.save("/work/native_photo_means.npy", photo_means)
np.save("/work/native_breed_means.npy", breed_means)

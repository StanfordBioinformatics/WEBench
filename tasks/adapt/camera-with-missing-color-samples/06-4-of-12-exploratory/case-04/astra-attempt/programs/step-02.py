# WHY: Inspect the supplied camera and weights to design an analytic input transformation.
import numpy as np
print("W keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("Camera:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values",
              np.linalg.svd(R[a,b], compute_uv=False))
T = np.asarray(W["conv1_w"])
print("conv1 norms by spatial site:", np.sqrt((T*T).sum(axis=(0,1))))
print("conv1 color Gram:\n", np.einsum('ocij,odij->cd',T,T))
for i in range(1,7):
    print(i, "weight norm", np.linalg.norm(W[f'conv{i}_w']),
          "gamma range", np.min(W[f'bn{i}_g']), np.max(W[f'bn{i}_g']),
          "mean range", np.min(W[f'bn{i}_mean']), np.max(W[f'bn{i}_mean']),
          "var median/range", np.median(W[f'bn{i}_var']),
          np.min(W[f'bn{i}_var']), np.max(W[f'bn{i}_var']))
np.savez('/work/source_arrays.npz',
         **{k: np.asarray(v) for k,v in W.items()})

# WHY: Compute class-to-conv4 weight alignments and compare them with conv4 row statistics.
import numpy as np
w = np.load("/work/weights.npz")
names = ["Abyssinian","Basset","Bengal","British","Egyptian","Pointer","Pyrenees","Havanese",
         "Chin","Maine","Pinscher","Persian","Pug","Shiba","Sphynx","Stafford"]
F2 = w["fc2_w"] - w["fc2_w"].mean(axis=0)
F1 = w["fc1_w"]
C6 = w["conv6_w"].sum(axis=(2,3))
C5 = w["conv5_w"].sum(axis=(2,3))
C4 = w["conv4_w"]
maps = {}
maps["linear"] = F2 @ F1 @ C6 @ C5
maps["headpos"] = np.maximum(F2,0) @ np.maximum(F1,0) @ C6 @ C5
maps["backrelu"] = np.maximum(np.maximum(F2 @ F1,0) @ C6,0) @ C5
maps["backpos"] = np.maximum(np.maximum(np.maximum(F2,0) @ F1,0) @ C6,0) @ C5
maps["allpos"] = np.maximum(F2,0) @ np.maximum(F1,0) @ np.maximum(C6,0) @ np.maximum(C5,0)
stats = {
    "bias": w["conv4_b"],
    "mean": C4.mean(axis=(1,2,3)),
    "l2": np.linalg.norm(C4.reshape(96,-1),axis=1),
    "pos": np.maximum(C4,0).sum(axis=(1,2,3)),
    "neg": np.minimum(C4,0).sum(axis=(1,2,3)),
}
for m,B in maps.items():
    if m=="allpos":
        B = B / (np.linalg.norm(B,axis=1,keepdims=True)+1e-15)
        B -= B.mean(axis=0)
    B = B / (np.linalg.norm(B,axis=1,keepdims=True)+1e-15)
    scores = np.array([B @ v for v in stats.values()]).T
    scores = (scores-scores.mean(axis=0))/(scores.std(axis=0)+1e-15)
    print("\n",m,"columns",list(stats))
    for j in range(16):
        print(f"{j:2} {names[j]:10}",np.round(scores[j],2))
    print("low-mean order",np.argsort(scores[:,1]))
    print("low-bias order",np.argsort(scores[:,0]))
np.savez("/work/weight_maps.npz",**maps)
print("\nconv4 singular values",np.round(np.linalg.svd(C4.reshape(96,-1),compute_uv=False)[:30],3))

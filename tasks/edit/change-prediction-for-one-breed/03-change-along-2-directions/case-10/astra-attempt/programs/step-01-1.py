# WHY: Inspect available arrays and head-weight structure, and prepare supplied images for EXECUTE.
import numpy as np, os
print(type(W))
print([(k, np.asarray(W[k]).shape) for k in W])
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    x=np.asarray(W[k])
    print(k, "range", x.min(),x.max(),"norm",np.linalg.norm(x))
os.makedirs("/work",exist_ok=True)
imgs=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]],axis=0)
np.save("/work/examples.npy",imgs)
for a,b in [(0,4),(4,12),(12,24),(24,36)]:
    np.save(f"/work/examples_{a}_{b}.npy",imgs[a:b])
np.savez("/work/weights.npz",**{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","close_breeds","unrelated_breeds"]})
C=np.asarray(W["fc2_w"])
margin=C[3]-np.max(C[:3],axis=0)
print("Destination-selective rows:",[(int(j),float(margin[j]),C[:,j].tolist(),float(np.linalg.norm(W["fc1_w"][j])),float(W["fc1_b"][j])) for j in np.argsort(margin)[-12:][::-1]])

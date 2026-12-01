# WHY: Inspect supplied weight shapes, scales, and breed-head geometry using weights only.
import numpy as np
names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
         "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
         "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
for name in names:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
C = A-A.mean(axis=0)
cos = C @ C.T / np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
breeds = ["Abyssinian","Bengal","Birman","Bombay","British Shorthair","Maine Coon",
          "Persian","Ragdoll","American Bulldog","American Pit Bull Terrier",
          "Basset Hound","Beagle","English Cocker Spaniel","English Setter","Keeshond",
          "Leonberger","Miniature Pinscher","Newfoundland","Pug","Samoyed"]
for i,s in enumerate(breeds):
    ix = np.argsort(-cos[i])
    print(i,s,"norm",round(float(np.linalg.norm(C[i])),4),"bias",round(float(b[i]),4),
          "near",[(breeds[j],round(float(cos[i,j]),3)) for j in ix if j!=i][:5])
print("fc2 singular values", np.linalg.svd(C,compute_uv=False))
print("fc1 singular values",np.linalg.svd(np.asarray(W["fc1_w"]),compute_uv=False)[::8])
np.savez("/work/supplied_head.npz",fc1_w=np.asarray(W["fc1_w"]),
         fc1_b=np.asarray(W["fc1_b"]),fc2_w=A,fc2_b=b)

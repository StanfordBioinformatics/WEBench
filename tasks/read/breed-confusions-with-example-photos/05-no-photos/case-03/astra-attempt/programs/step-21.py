# WHY: Summarize fixed diagnostic measurements and decompose weight matrices; neither step fits a model or evaluates a network.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
Ls=[]
for n in range(9,15):
    f=np.load(f"/work/pass_{n}.npz")
    k=next(k for k in f.files if "outputs" in k)
    Ls.append(np.asarray(f[k]).reshape(-1,8))
L=np.concatenate(Ls).reshape(2,6,8,8)
M=np.load("/work/geometry_meta.npz")
print("Mean logits by coat, across all fixed shapes and both realizations")
for name,row in zip(M["coat_names"],L.mean(axis=(0,1))):
    print(name,row)
print("Mean softmax by coat (synthetic diagnostics, NOT breed probabilities)")
for name,row in zip(M["coat_names"],softmax(L,axis=-1).mean(axis=(0,1))):
    print(name,row)
print("Geometry effects, averaged over coats and realizations")
for name,row in zip(M["shape_names"],L.mean(axis=(0,2))):
    print(name,row)
print("Cat contrasts for each coat: 1-0, 3-1, 5-3, 0-5")
C=L.mean(axis=(0,1))
for name,row in zip(M["coat_names"],C):
    print(name,np.array([row[1]-row[0],row[3]-row[1],row[5]-row[3],row[0]-row[5]]))
np.save("/work/geometry_logits.npy",L)
for headname,H in [
    ("fc2",np.asarray(W["fc2_w"])),
    ("fc2_fc1",np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"]))
]:
    for ids in [[0,1,3,5],[2,4,6,7]]:
        Z=H[ids]-H[ids].mean(axis=0)
        Q=Z@Z.T
        ev,U=np.linalg.eigh(Q)
        print(headname,ids,"Gram eigenvalues",ev)
        print("eigenvectors descending\n",U[:,::-1])

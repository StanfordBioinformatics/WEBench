# WHY: Construct the 96-unit head analytically from weight tensors and sign margins derived from data summaries.
import numpy as np
S=np.asarray(W["src_W"],dtype=np.float64)
b=np.asarray(W["src_b"],dtype=np.float64)
A=np.asarray(W["src_A"],dtype=np.float64)
c=np.asarray(W["src_c"],dtype=np.float64)
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
T=np.column_stack([S,b])
M=np.load("/work/moments.npz")
lab=M["groups"]; mu=M["mu"]; sd=M["sd"]
groups=[np.where(lab==g)[0] for g in range(lab.max()+1)]
cancel=[]; singles=[]
for g,ix in enumerate(groups):
    if len(ix)==1:
        singles.append(g)
    else:
        ref=T[ix[0]]
        r=T[ix]@ref/(ref@ref)
        ratio=np.linalg.norm(A[:,ix]@np.abs(r))/(np.linalg.norm(A[:,ix],axis=0)@np.abs(r))
        if ratio < .01:
            cancel.append(g)
need=len(groups)-len(cancel)+12-96
stable=sorted(singles,key=lambda g:-abs(mu[groups[g][0]])/sd[groups[g][0]])[:need]
B=.5*A@S
k=c+.5*A@b
V=[]; d=[]; C=[]
for g,ix in enumerate(groups):
    if g in cancel:
        continue
    if g in stable:
        i=ix[0]; s=np.sign(mu[i])
        B += .5*s*np.outer(A[:,i],S[i])
        k += .5*s*A[:,i]*b[i]
        continue
    if len(ix)==1:
        i=ix[0]
        V.append(S[i].copy()); d.append(b[i]); C.append(.5*A[:,i])
    else:
        signs=np.sign(T[ix]@T[ix[0]])
        tensor=(A[:,ix]*signs[None,:])@T[ix]
        u,sv,vh=np.linalg.svd(tensor,full_matrices=False)
        out=u[:,0]
        form=sv[0]*vh[0]
        if form@T[ix[0]] < 0:
            out=-out; form=-form
        V.append(form[:-1]); d.append(form[-1]); C.append(.5*out)
n_kinks=len(V)
min_B=np.maximum(B,0)@lo+np.minimum(B,0)@hi
shift=1.0-min_B
for j in range(12):
    V.append(B[j]); d.append(shift[j]); C.append(np.eye(12)[:,j])
V=np.asarray(V,dtype=np.float64)
d=np.asarray(d,dtype=np.float64)
C=np.asarray(C,dtype=np.float64).T
e=np.asarray(k-shift,dtype=np.float64)
assert V.shape==(96,128) and C.shape==(12,96)
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e12 for a in [V,d,C,e])
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",cancel_groups=np.array(cancel),stable_groups=np.array(stable),
         linearized_units=np.array([groups[g][0] for g in stable]),B=B,k=k)
print("Omitted cancelling pairs:",[groups[g].tolist() for g in cancel])
print("Linearized singleton units:",[int(groups[g][0]) for g in stable])
print("Nonlinear units:",n_kinks,"affine carriers:",12)
print("Carrier preactivation lower bounds:",
      np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:])
print("Maximum submitted magnitude:",max(np.max(np.abs(a)) for a in [V,d,C,e]))
rng=np.random.default_rng(8008)
indices=rng.permutation(len(W["calibration"]))[:400]
np.save("/work/validation_indices.npy",indices)
for i in range(50):
    np.save(f"/work/validation_{i:02d}.npy",np.asarray(W["calibration"])[indices[8*i:8*i+8]])
print("Saved 50 validation batches, eight supplied calibration vectors per batch.")

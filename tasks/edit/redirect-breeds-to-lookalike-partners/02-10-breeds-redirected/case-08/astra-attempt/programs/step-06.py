# WHY: Write the final head using the stated weight-only radial merge.
# The common shift is determined solely by fc1/fc2 weight geometry.
import numpy as np
Z=np.load("/work/given.npz")
A=np.array(Z["fc2_w"],dtype=np.float64)
b=np.array(Z["fc2_b"],dtype=np.float64)
R=Z["redirect"].astype(int)
A-=A.mean(axis=0)
b-=b.mean()

# A positive, weight-derived direction; no activations are evaluated.
u=np.linalg.norm(Z["fc1_w"],axis=1)
u=u/np.linalg.norm(u)
n2=np.sum(A*A,axis=1)
Au=A@u
alpha=-0.5*np.dot(Au,n2-n2.mean())/np.dot(Au,Au)
c=alpha*u
V=A+c
v2=np.sum(V*V,axis=1)

# Normalize each weighted pair mean to its weighted RMS member radius.
p_target=0.55
active_w=[]
active_b=[]
gains=[]
for src,tgt in R:
    m=(1-p_target)*V[src]+p_target*V[tgt]
    r2=(1-p_target)*v2[src]+p_target*v2[tgt]
    gain=np.sqrt(r2/np.dot(m,m))
    active_w.append(gain*m-c)
    active_b.append(gain*((1-p_target)*b[src]+p_target*b[tgt]))
    gains.append(gain)
active_w=np.asarray(active_w,dtype=np.float64)
active_b=np.asarray(active_b,dtype=np.float64)

# Common-logit centering does not change the active argmax.
active_w-=active_w.mean(axis=0)
active_b-=active_b.mean()
new_w=np.zeros((20,128),dtype=np.float64)
new_b=np.full(20,-1e6,dtype=np.float64)
for j,(_,tgt) in enumerate(R):
    new_w[tgt]=active_w[j]
    new_b[tgt]=active_b[j]

assert len(set(R[:,1]))==10
assert set(R[:,0]).isdisjoint(set(R[:,1]))
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Target/source mixing:",p_target,1-p_target)
print("Common-shift norm:",np.linalg.norm(c))
print("Pair gains:",np.round(gains,5))
print("Active row norms:",np.round(np.linalg.norm(active_w,axis=1),5))
print("Max active weight magnitude:",np.max(np.abs(active_w)))
print("Active bias range:",active_b.min(),active_b.max())
print("No network executions or photographic accuracy tests were performed.")

# WHY: Inspect co-occurring positive coefficients in learned head-weight columns; this uses weights only, not examples or activations.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
B=w["fc2_w"].copy()
B-=B.mean(axis=0,keepdims=True)
norm=np.linalg.norm(w["fc1_w"],axis=1)
order=np.argsort(B,axis=0)[::-1]
C=np.zeros((8,8)); E=np.zeros((8,8)); N=np.zeros((8,8),int)
for k in range(128):
    a,b=order[:2,k]
    N[a,b]+=1
    C[a,b]+=max(0,B[b,k])*norm[k]
    E[a,b]+=(B[a,k]-B[order[2,k],k])*max(0,B[b,k])*norm[k]
print("Directed top-two counts (row largest, column second):\n",N)
print("Top-two positive secondary mass:\n",C)
print("Top-two selective pair mass:\n",E)
for u in [3,4,5,7]:
    inds=np.where(order[0]==u)[0]
    inds=inds[np.argsort(B[u,inds]*norm[inds])[::-1]]
    print("Leading weight columns for unit",u)
    for k in inds[:8]:print(int(k),"fc1 norm",round(float(norm[k]),3),"coefficients",B[:,k])
# Direct positive-overlap matrices at the head and its linear weight projection.
for name,A in [("fc2",B),("fc2_fc1",B@w["fc1_w"])]:
    P=np.maximum(A,0)
    R=P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1))
    print(name,"positive-direction overlap:\n",R)

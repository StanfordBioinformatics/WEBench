# WHY: Project output weights onto weight-derived feature subspaces and inspect the remaining row offsets.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
L,s,R=np.linalg.svd(U,full_matrices=False)
print("Noncentered fc1 left singular subspaces")
for rank in [2,4,6,8,10,12,16,20,24,32,48,64]:
    E=L[:,:rank]
    resid=V-(V@E)@E.T
    rem=np.ones(128)-E@(E.T@np.ones(128))
    # Offset estimate after accounting for the structured component.
    offsets=(V@rem)/(rem@rem)
    print("rank",rank,"offsets",offsets,"residual sd",resid.std(1))
# Frozen-trunk-led subspaces carried through fc1, rather than selected by fc1 alone.
e,B=np.linalg.eigh(F@F.T)
B=B[:,::-1]
print("Frozen-trunk-led head subspaces")
for rank in [4,6,8,10,12,16,20,24,32,48,64]:
    E,_=np.linalg.qr(U@B[:,:rank])
    rem=np.ones(128)-E@(E.T@np.ones(128))
    offsets=V@rem/(rem@rem)
    print("rank",rank,"offsets",offsets)
# Ridge variant of the same decomposition.
for ridge in [.05,.1,.2,.5,1.,2.]:
    A=L@np.diag(s*s/(s*s+ridge))@L.T
    rem=np.ones(128)-A@np.ones(128)
    print("ridge",ridge,"offsets",V@rem/np.sum(rem))
print("top output weights and corresponding incoming-row means")
for j in range(12):
    ids=np.argsort(V[j])[-5:][::-1]
    print(j,[(int(i),round(V[j,i],5),round(U[i].mean(),5)) for i in ids])

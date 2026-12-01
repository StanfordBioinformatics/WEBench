# WHY: Construct alternative backward directions solely from weight signs and
# products. No forward network evaluation or behavioral fitting is performed.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
A=W["fc2_w"]; Ac=A-A.mean(axis=0); F=W["fc1_w"]; B=S["D6"]
r=S["residual_0.1_0.15"]
mu5=np.load("/work/bn5_scale_direction.npy")
allq={}
for mode in ["signed","headpos","headpos_p_pos","softgates","classunit"]:
    if mode=="signed":
        Q=Ac@F@B
    elif mode=="headpos":
        Q=np.maximum(Ac,0)@F@B
    elif mode=="headpos_p_pos":
        P=np.maximum(Ac,0)@F
        Q=np.maximum(P,0)@B
    elif mode=="softgates":
        ah=Ac*(.5+.3*np.tanh(Ac/.06))
        P=ah@F
        Q=(P*(.5+.3*np.tanh(P/.1)))@B
    else:
        P=np.maximum(Ac,0)
        P=P/np.linalg.norm(P,axis=1)[:,None]
        P=P@F
        P=np.maximum(P,0)
        P=P/np.linalg.norm(P,axis=1)[:,None]
        Q=P@B
    for qpos in [False,True]:
        q=np.maximum(Q,0) if qpos else Q.copy()
        q=q-q.mean(axis=0)
        name=mode+("_qpos" if qpos else "")
        allq[name]=q
        nr=np.linalg.norm(q,axis=1)
        print(name)
        print("dot residual",q@r)
        print("normed",q@r/nr)
        print("mean-removed",(q@(r-r.mean()))/nr)
        coeff=np.linalg.solve(q@q.T+np.mean(nr**2)*.1*np.eye(12),q@r)
        print("ridge coefficients",coeff)
        rows=[]
        for i,j in combinations(range(12),2):
            v,e=nnls(-q[[i,j]].T,r)
            rows.append((round(e,4),i,j,np.round(v,3)))
        print("top pairs",sorted(rows,key=lambda x:x[0])[:4])
np.savez("/work/backward_directions.npz",**allq)

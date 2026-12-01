# WHY: Compute controllability/observability from weight-derived linear systems, and compare nonlinear input signatures.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/sources.npz")
parts={p:np.load("/work/"+p+"_partition.npz") for p in ["A","B"]}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
Ms=[]; Cs=[]; Ds=[]; sigs=[]
for p in ["A","B"]:
    P=parts[p]; core=P["core"]; lin=P["lin"]; m=len(lin)
    M=P["M"]; C=np.column_stack((P["C"],(1-P["z"])*P["b"]))
    wh=S[p+"_W_hh"].reshape(3,64,64)
    D=np.vstack([wh[g][np.ix_(core,lin)] for g in range(3)]+[S[p+"_V"][:,lin]])
    Ms.append(M); Cs.append(C); Ds.append(D)
    G=solve_discrete_lyapunov(M,C@C.T)
    O=solve_discrete_lyapunov(M.T,D.T@D)
    ge,U=np.linalg.eigh((G+G.T)/2)
    root=U*np.sqrt(np.maximum(ge,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(root.T@O@root),0))[::-1]
    print(p,"controllability sqrt eigs",np.sqrt(np.maximum(ge,0))[::-1])
    print(p,"Hankel singular values",hsv)
    ev,E=np.linalg.eig(M)
    Ei=np.linalg.inv(E)
    reach=np.linalg.norm(Ei@C,axis=1)
    obs=np.linalg.norm(D@E,axis=0)
    idx=np.argsort(-reach*obs)
    print(p,"modes: eigenvalue, input size, readout size")
    for j in idx:
        print(str(np.round(ev[j],8)),round(reach[j],9),round(obs[j],5))
    wi=S[p+"_W_ih"].reshape(3,64,8)[:,core]
    bi=S[p+"_b_ih"].reshape(3,64)[:,core]
    bh=S[p+"_b_hh"].reshape(3,64)[:,core]
    # Reset/update total bias, and candidate split bias, for sign-compatible comparisons.
    sigs.append((wi,bi,bh))
M=block_diag(*Ms); C=np.vstack(Cs); D=block_diag(*Ds)
G=solve_discrete_lyapunov(M,C@C.T)
O=solve_discrete_lyapunov(M.T,D.T@D)
ge,U=np.linalg.eigh((G+G.T)/2)
root=U*np.sqrt(np.maximum(ge,0))[None,:]
hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(root.T@O@root),0))[::-1]
print("JOINT controllability sqrt eigs",np.sqrt(np.maximum(ge,0))[::-1])
print("JOINT Hankel singular values",hsv)
np.savez("/work/linear_joint.npz",M=M,C=C,D=D,G=G,O=O)
wa,ba,ha=sigs[0]; wb,bb,hb=sigs[1]
dist=[]
for i in range(wa.shape[1]):
    row=[]
    for j in range(wb.shape[1]):
        row.append(min(np.linalg.norm(wa[:2,i]-wb[:2,j])+np.linalg.norm(ba[:2,i]+ha[:2,i]-bb[:2,j]-hb[:2,j])+
                       np.linalg.norm(wa[2,i]-sgn*wb[2,j])+abs(ba[2,i]-sgn*bb[2,j])+abs(ha[2,i]-sgn*hb[2,j])
                       for sgn in [1,-1]))
    dist.append(row)
dist=np.array(dist)
print("A core nearest B input+bias signatures")
for i in range(dist.shape[0]):
    j=np.argmin(dist[i])
    print(parts["A"]["core"][i],parts["B"]["core"][j],dist[i,j])

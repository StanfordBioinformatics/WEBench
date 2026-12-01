# WHY: Derive weight-only linear reservoir equations and inspect their spectra and reducibility.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for p in ("A","B"):
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    D=np.where(np.linalg.norm(I[0],axis=1)+np.linalg.norm(R[0],axis=1)>0)[0]
    C=np.setdiff1d(np.arange(64),D)
    r=(1+np.tanh((bi[0,C]+bh[0,C])/2))/2
    z=(1+np.tanh((bi[1,C]+bh[1,C])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(C,C)]
    U=(1-z)[:,None]*I[2,C]
    b=(1-z)*(bi[2,C]+r*bh[2,C])
    O=np.vstack([R[g][np.ix_(D,C)] for g in range(3)]+[S[p+"_V"][:,C]])
    ev=la.eigvals(L)
    print("\n",p,"constant gates r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("L eigenvalues:",ev[np.argsort(-abs(ev))])
    print("L norm",la.norm(L,2),"U norm",la.norm(U),"b",b)
    Q=np.column_stack([U,b])
    P=la.solve_discrete_lyapunov(L,Q@Q.T)
    G=la.solve_discrete_lyapunov(L.T,O.T@O)
    print("reach gramian eigenvalues",la.eigvalsh(P)[::-1])
    ps,pu=la.eigh(P)
    ph=pu*np.sqrt(np.maximum(ps,0))
    hs=la.eigvalsh(ph.T@G@ph)
    print("Hankel singular values",np.sqrt(np.maximum(hs,0))[::-1])
    for k,v in dict(D=D,C=C,r=r,z=z,L=L,U=U,b=b,O=O).items(): out[p+"_"+k]=v
L=la.block_diag(out["A_L"],out["B_L"])
Q=np.column_stack([np.vstack([out["A_U"],out["B_U"]]),np.r_[out["A_b"],out["B_b"]]])
O=la.block_diag(out["A_O"],out["B_O"])
P=la.solve_discrete_lyapunov(L,Q@Q.T)
G=la.solve_discrete_lyapunov(L.T,O.T@O)
ps,pu=la.eigh((P+P.T)/2); ph=pu*np.sqrt(np.maximum(ps,0))
hsv=np.sqrt(np.maximum(la.eigvalsh(ph.T@G@ph),0))[::-1]
print("\nJOINT reach gramian eigenvalues",ps[::-1])
print("JOINT Hankel singular values",hsv)
out.update(L=L,Q=Q,O=O,P=P,G=G,hsv=hsv)
np.savez("/work/linear_parts.npz",**out)

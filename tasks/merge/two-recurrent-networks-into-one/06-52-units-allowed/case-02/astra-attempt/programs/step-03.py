# WHY: Derive constant-gate linear operators algebraically and inspect their spectra and weight-derived reachable subspaces.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz")
saved={}
np.set_printoptions(precision=8,suppress=True,linewidth=160)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    assert np.all(R[:2,L]==0) and np.all(R[2][np.ix_(L,N)]==0)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*I[2,L]
    b=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[:,N,:][:,:,L].reshape(-1,len(L)),D[p+"_V"][:,L]])
    print("\n",p,"L",L,"N",N)
    print("constant gates r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("M singular values",la.svdvals(M))
    vals,U=la.eig(M)
    order=np.argsort(-np.abs(vals)); vals=vals[order]; U=U[:,order]
    print("M eigenvalues",vals)
    print("eigenvector condition",np.linalg.cond(U))
    print("G singular values",la.svdvals(G),"b norm",la.norm(b))
    print("C singular values",la.svdvals(C))
    K=np.column_stack([G,b])
    cols=[]
    for k in range(128):
        cols.append(K); K=M@K
    print("reachability singular values",la.svdvals(np.concatenate(cols,axis=1)))
    print("modal G+b norms",la.norm(la.solve(U,np.column_stack([G,b])),axis=1))
    for name,a in dict(L=L,N=N,r=r,z=z,M=M,G=G,b=b,C=C).items():
        saved[p+"_"+name]=a
np.savez("/work/linear_structure.npz",**saved)

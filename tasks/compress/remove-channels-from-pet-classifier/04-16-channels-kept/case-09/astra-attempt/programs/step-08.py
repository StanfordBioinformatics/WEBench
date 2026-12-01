# WHY: Construct alternative weight-only covariance metrics for a robust tensor factorization, without evaluating any network.
import numpy as np
D=np.load("/work/source_weights.npz")
base=dict(np.load("/work/pooled_geometry.npz"))
S=np.load("/work/metric.npz")["S"]
Q=D["conv6_w"].reshape(128,128,7)/np.sqrt(D["bn6_var"][:,None,None]+1e-5)
edge=base["edge"];rho=float(base["rho"])
off=np.arange(-3,4)
mask=((np.arange(8)[:,None]+off[None,:]>=0)&(np.arange(8)[:,None]+off[None,:]<8)).astype(float)
def make(S,global_fraction,hr):
    G=np.empty((8,8,128,128))
    for r in range(8):
        for s in range(8):
            R=global_fraction+(1-global_fraction)*rho**np.abs((r+off)[:,None]-(s+off)[None,:])
            R*=mask[r,:,None]*mask[s,None,:]
            G[r,s]=np.einsum("ict,cd,tu,jdu->ij",Q,S,R,Q,optimize=True)
    v=np.mean([np.diag(G[r,r]) for r in range(8)],axis=0)
    scale=np.sqrt(v/np.maximum(1-np.mean(edge**2,axis=1),.1))
    G/=scale[None,None,:,None]*scale[None,None,None,:]
    C=np.mean([G[r,r] for r in range(8)],axis=0)+edge@edge.T/8
    h=np.array([(8+2*np.sum((8-np.arange(1,8))*hr[1:]**n))/64 for n in range(41)])
    return dict(Gs=G,edge=edge,C=C,h=h)
np.savez("/work/geometry_rawpool.npz",**make(np.diag(np.diag(S)),0,base["hr"]))
np.savez("/work/geometry_globalpool.npz",**make(S,.3,.3+.7*base["hr"]))
C=.8*base["C"]+.2*np.load("/work/geometry.npz")["raw"]
np.savez("/work/geometry_local.npz",Gs=C[None,None],edge=np.zeros((128,1)),C=C,h=np.ones(41))
print("alternative covariance metrics saved")

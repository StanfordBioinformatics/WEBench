import numpy as np
D=np.load("/work/source.npz"); M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]
pairs=D["planes"].astype(int); Q=np.linalg.inv(C); n=len(D["deploy_x"])
bound=4*np.pi/9
lo=np.r_[np.full(6,-bound),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
def calc(p, grad=True):
    p=np.atleast_2d(p); N=len(p)
    T=np.zeros((N,12,12)); dT=np.zeros_like(T)
    c=np.cos(p[:,:6])*np.exp(-p[:,6:12])
    s=np.sin(p[:,:6])*np.exp(-p[:,6:12])
    for b,(i,j) in enumerate(pairs):
        T[:,i,i]=T[:,j,j]=c[:,b]
        T[:,i,j]=s[:,b]; T[:,j,i]=-s[:,b]
        dT[:,i,i]=dT[:,j,j]=-s[:,b]
        dT[:,i,j]=c[:,b]; dT[:,j,i]=-c[:,b]
    v=m-p[:,12:]
    r=np.einsum("nij,nj->ni",T,v)-mu
    qr=r@Q
    H=Q@T@S
    val=2*n*p[:,6:12].sum(axis=1)+.5*(n-1)*np.sum(H*T,axis=(1,2))+.5*n*np.sum(r*qr,axis=1)
    if not grad: return val
    G=(n-1)*H+n*qr[:,:,None]*v[:,None,:]
    g=np.empty_like(p)
    for b,ij in enumerate(pairs):
        gg=G[:,ij[:,None],ij]; tt=T[:,ij[:,None],ij]; dt=dT[:,ij[:,None],ij]
        g[:,b]=np.sum(gg*dt,axis=(1,2))
        g[:,6+b]=2*n-np.sum(gg*tt,axis=(1,2))
    g[:,12:]=-n*np.einsum("nji,nj->ni",T,qr)
    return val,g

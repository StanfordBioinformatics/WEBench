# WHY: Improve the analytic pooling surrogate using only Gram matrices of shifted kernels.
from pathlib import Path
p=Path("/work/transfer_lib.py")
p.write_text(p.read_text()+r'''

def gaussian_width4(G):
    # E[max of four centered Gaussian projections], determined solely by their Gram matrix.
    # Conditional two-dimensional orthant probabilities give a closed-form pair sum.
    G=np.asarray(G)
    result=np.zeros(G.shape[:-2])
    for i in range(4):
        for j in range(i):
            others=[k for k in range(4) if k not in (i,j)]
            a,b=others
            vd=np.maximum(G[...,i,i]+G[...,j,j]-2*G[...,i,j],1e-14)
            va=G[...,i,i]+G[...,a,a]-2*G[...,i,a]
            vb=G[...,i,i]+G[...,b,b]-2*G[...,i,b]
            cab=G[...,i,i]-G[...,i,b]-G[...,a,i]+G[...,a,b]
            cad=G[...,i,i]-G[...,i,j]-G[...,a,i]+G[...,a,j]
            cbd=G[...,i,i]-G[...,i,j]-G[...,b,i]+G[...,b,j]
            ca=np.maximum(va-cad*cad/vd,1e-14)
            cb=np.maximum(vb-cbd*cbd/vd,1e-14)
            rho=np.clip((cab-cad*cbd/vd)/np.sqrt(ca*cb),-1,1)
            result+=np.sqrt(vd/(2*np.pi))*(.25+np.arcsin(rho)/(2*np.pi))
    return result

def pool_kernel_metric(c,ell,long):
    R=space(c,c,ell,long)
    Ra=spatial_gram(c,c,ell,long,True,True)
    # Fixed Gaussian-max variance interpolation; no fitted behavioral quantities.
    return Ra+.34*(R-Ra)

def gram(w,C,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(w.shape[2],w.shape[3],dilation)
    R=pool_kernel_metric(p,ell,long) if pool else space(p,p,ell,long)
    a=w.reshape(w.shape[0],w.shape[1],-1)
    b=np.einsum("oiu,ij,uv->ojv",a,C,R,optimize=True)
    return np.einsum("oiu,piu->op",b,a,optimize=True)

def metric(C,kh=3,kw=3,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(kh,kw,dilation)
    R=pool_kernel_metric(p,ell,long) if pool else space(p,p,ell,long)
    return np.kron(C,R)

def pool_shift(w,C,ell=1.1,long=4.,dilation=1):
    p=coords(w.shape[2],w.shape[3],dilation)
    phases=np.array([[0,0],[0,1],[1,0],[1,1]])
    a=w.reshape(w.shape[0],w.shape[1],-1)
    G=np.zeros((len(w),4,4))
    for i in range(4):
        for j in range(i+1):
            R=space(p+phases[i],p+phases[j],ell,long)
            G[:,i,j]=G[:,j,i]=np.einsum("oiu,ij,uv,ojv->o",a,C,R,a,optimize=True)
    return gaussian_width4(G)

def finite_gram(w,C,ell=1.1,long=4.,size=8):
    p=coords(w.shape[2],w.shape[3])
    span=np.maximum(np.maximum(p[:,None,:],p[None,:,:]),0)-np.minimum(np.minimum(p[:,None,:],p[None,:,:]),0)
    occ=np.prod(np.maximum(0,1-span/size),axis=-1)
    R=space(p,p,ell,long)*occ
    a=w.reshape(w.shape[0],w.shape[1],-1)
    b=np.einsum("oiu,ij,uv->ojv",a,C,R,optimize=True)
    return np.einsum("oiu,piu->op",b,a,optimize=True)
''')
p=Path("/work/build_first.py")
s=p.read_text()
s=s.replace('M+=np.eye(27)*(.003*np.trace(M)/27)',
'''Mavg=M.copy()
PhaseGram=np.empty((4,4,27,27))
for i in range(4):
    for j in range(4):
        PhaseGram[i,j]=B[i]@K@B[j].T+N[i]@Kn@N[j].T
Mpre=np.mean([PhaseGram[i,i] for i in range(4)],axis=0)
M=Mavg+.34*(Mpre-Mavg)
M+=np.eye(27)*(.003*np.trace(M)/27)''')
s=s.replace('U=np.linalg.solve(M,(A@K@Bavg.T).T).T',
'''U=np.linalg.solve(Mavg+np.eye(27)*(.003*np.trace(Mavg)/27),(A@K@Bavg.T).T).T''')
s=s.replace('shift=sum(np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",a,d,a),0)) for d in D)/np.sqrt(2*np.pi)',
'''PG=np.einsum("oi,abij,oj->oab",a,PhaseGram,a,optimize=True)
shift=gaussian_width4(PG)''')
p.write_text(s)
exec(compile(p.read_text(),str(p),"exec"))
exec(compile(Path("/work/build_middle.py").read_text(),"/work/build_middle.py","exec"))

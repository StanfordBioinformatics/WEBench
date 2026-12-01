# WHY: Construct covariance-weighted kernel projections and measure only weight-space errors.
import numpy as np

z=np.load("/work/source_weights.npz")
w=z["conv1_w"].reshape(32,45)
models=np.load("/work/spectral_model_diagnostics.npy")
N=256
freq=np.fft.fftfreq(N)*2*np.pi
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fy*fy+fx*fx
ps=[]
for row in models:
    cutoff,beta,alpha,rho,blur,sd=row
    if cutoff <= .10001 and beta >= .249:
        p=(r2+cutoff**2)**(-alpha/2)*np.exp(-blur**2*r2)
        ps.append(p/p.sum())
p=np.mean(ps,axis=0)
corr=np.fft.ifft2(p).real*N*N
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
sel=np.array([i for i,(y,x) in enumerate(pos) if abs(x)<=1])
d=pos[:,None,:]-pos[None,:,:]
Csp=corr[d[:,:,0]%N,d[:,:,1]%N]
rgb=np.full((3,3),.9465); np.fill_diagonal(rgb,1.)
valid=np.array([[(0<=2*i+y<64) and (0<=2*j+x<64)
                 for y,x in pos] for i in range(32) for j in range(32)],dtype=float)
mask=valid.T@valid/len(valid)
idx=np.concatenate([sel+15*c for c in range(3)])
D=np.kron(np.eye(3),np.ones((1,9)))
dcs=w.reshape(32,3,15).sum(axis=2)
save=dict(Csp=Csp,rgb=rgb,mask=mask,idx=idx,psd=p,positions=pos)
for border in [0., .5, 1.]:
    C=np.kron(rgb,Csp*((1-border)+border*mask))
    Css=C[np.ix_(idx,idx)]
    Cbs=C[:,idx]
    invD=np.linalg.solve(Css,D.T)
    invsmall=np.linalg.inv(D@invD)
    q0=np.linalg.solve(Css,(w@Cbs).T).T
    wp=q0+(dcs-q0@D.T)@invsmall@invD.T
    base=dcs@invsmall@invD.T
    q=wp-base
    e=np.einsum("oi,ij,oj->o",w,C,w)
    ep=np.einsum("oi,ij,oj->o",wp,Css,wp)
    eb=np.einsum("oi,ij,oj->o",base,Css,base)
    eq=np.einsum("oi,ij,oj->o",q,Css,q)
    cross=np.einsum("oi,ij,oj->o",w,Cbs,wp)
    gain=np.sqrt(np.maximum(e-eb,0)/np.maximum(eq,1e-20))
    gain=np.maximum(gain,1.)
    wn=base+gain[:,None]*q
    en=np.einsum("oi,ij,oj->o",wn,Css,wn)
    cn=np.einsum("oi,ij,oj->o",w,Cbs,wn)
    print("\nPadding weight",border)
    print("filter / projected norm ratio / projection correlation / residual gain / adjusted relative error")
    for i in range(32):
        print(i, *np.round([np.sqrt(ep[i]/e[i]),cross[i]/np.sqrt(e[i]*ep[i]),
                           gain[i],np.sqrt(max(e[i]+en[i]-2*cn[i],0)/e[i])],4))
    # A scalar spatial version shows how an omitted pixel is represented.
    sp=Csp*((1-border)+border*mask)
    ss=sp[np.ix_(sel,sel)]
    T=np.linalg.solve(ss,sp[:,sel].T).T
    u=np.linalg.solve(ss,np.ones(9)); u/=u.sum()
    T+=(1-T.sum(axis=1))[:,None]*u[None,:]
    print("Mapping for omitted centre-row left pixel:\n",np.round(T[5].reshape(3,3),4))
    save[f"projection_{border}"]=wp.reshape(32,3,3,3)
    save[f"norm_preserving_{border}"]=wn.reshape(32,3,3,3)
np.savez("/work/projection_diagnostics.npz",**save)

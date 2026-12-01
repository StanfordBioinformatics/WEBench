# WHY: Construct kernels by coefficient-space projection with exact colour-DC constraints and spectral-norm restoration.
import numpy as np
from scipy.linalg import block_diag
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
Q=np.load("/work/opponent_basis.npy")
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,45)
p=np.load("/work/metric_fit_1.npz")["parameters"]
alpha,blur,lk,lr,lg=p
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.flatnonzero(abs(coords[:,1])<=1)
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
delta=coords[:,None,:]-coords[None,:,:]
Cs=[]
for k,scale in enumerate([1,np.exp(lr),np.exp(lg)]):
    sp=(r2+np.exp(2*lk))**(-(alpha+(0.4 if k else 0))/2)*np.exp(-blur*blur*r2)
    ac=np.fft.ifft2(sp).real
    Cs.append(scale*ac[delta[:,:,0]%N,delta[:,:,1]%N]/ac[0,0])
    print("component",k,"relative scale",scale,"spatial correlations",
          np.round(ac[0,[1,2]]/ac[0,0],5))
Css=block_diag(*Cs)
Ctt=block_diag(*[C[np.ix_(keep,keep)] for C in Cs])
Cts=block_diag(*[C[keep,:] for C in Cs])
A=np.zeros((3,27))
for k in range(3):
    A[k,k*9:(k+1)*9]=1
dc=a.reshape(32,3,15).sum(axis=2)
U=np.linalg.solve(Ctt,A.T)
B=U@np.linalg.inv(A@U)
base=dc@B.T
unconstrained=np.linalg.solve(Ctt,Cts@a.T).T
proj=unconstrained+(dc-unconstrained@A.T)@B.T
direction=proj-base
energy=lambda x,C: np.einsum("oi,ij,oj->o",x,C,x)
es=energy(a,Css)
eb=energy(base,Ctt)
ed=energy(direction,Ctt)
gain=np.sqrt(np.maximum(es-eb,0)/np.maximum(ed,1e-30))
balanced=base+gain[:,None]*direction
def save_kernel(name,t):
    ww=np.einsum("kc,okuv->ocuv",Q,t.reshape(32,3,3,3))
    np.savez("/work/"+name+".npz",conv1_w=ww.astype(np.float64),conv1_b=b.astype(np.float64))
    return ww
wp=save_kernel("projection",proj)
wb=save_kernel("balanced",balanced)
# A simple DC-preserving fold is an independently specified coefficient-space reference.
fold=w[:,:,:,1:4].copy()
fold[:,:,:,0]+=w[:,:,:,0]
fold[:,:,:,2]+=w[:,:,:,4]
np.savez("/work/fold.npz",conv1_w=fold.astype(np.float64),conv1_b=b.astype(np.float64))
tf=np.einsum("kc,ocuv->okuv",Q,fold).reshape(32,27)
print("norm-restoration gains:",np.round(gain,3))
print("max DC error",np.max(abs(wb.sum(axis=(2,3))-w.sum(axis=(2,3)))))
down2=np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3))
Gs=a@Css@a.T
def corrmat(G):
    s=np.sqrt(np.diag(G))
    return G/(s[:,None]*s[None,:])
for name,t in [("fold",tf),("projection",proj),("balanced",balanced)]:
    et=energy(t,Ctt)
    cross=np.einsum("oi,ij,oj->o",t,Cts,a)
    err=es+et-2*cross
    cor=cross/np.sqrt(es*et)
    Gt=t@Ctt@t.T
    print(name,"weighted coefficient residual",np.sqrt(np.dot(down2,err)/np.dot(down2,es)),
          "correlation-matrix RMS difference",np.sqrt(np.mean((corrmat(Gt)-corrmat(Gs))**2)))
    print("coefficient-metric correlations:",np.round(cor,3))
    print("norm ratios:",np.round(np.sqrt(et/es),3))
np.savez("/work/projection_analysis.npz",Css=Css,Ctt=Ctt,Cts=Cts,source=a,
         base=base,projection=proj,balanced=balanced,Q=Q,parameters=p)

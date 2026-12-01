# WHY: Analyze padding-aware weight Grams and construct a constrained kernel projection entirely from weight tensors.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
B=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
B/=np.linalg.norm(B,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",B,w).reshape(32,3,15)
outnorm=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
diff=coords[:,None,:]-coords[None,:,:]
ix=np.flatnonzero(abs(coords[:,1])<=1)
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+coords[None,:,:]>=0)&(centres[:,None,:]+coords[None,:,:]<64),axis=2)
mask=valid.T.astype(float)@valid.astype(float)/len(centres)
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def gram(alpha,blur):
    C=np.fft.ifft2((r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    C/=C[0,0]
    return C[diff[:,:,0]%N,diff[:,:,1]%N]
for padweight in [0,.5,1]:
    best=None
    for alpha in np.arange(2.6,4.01,.1):
        for blur in np.arange(0,.61,.1):
            G=gram(alpha,blur)*(1-padweight+padweight*mask)
            en=np.einsum("ocp,pq,ocq->oc",wc,G,wc)
            for ratio in np.geomspace(.008,.08,31):
                E=en[:,0]+ratio*(en[:,1]+en[:,2])
                value=np.std(.5*np.log(E)-.5*np.log(outnorm))
                record=(value,alpha,blur,ratio)
                if best is None or record<best: best=record
    print("padding weight",padweight,"best [dispersion,alpha,blur,chroma/luma]",np.round(best,6))
G=gram(3.2,.15)
H=G[np.ix_(ix,ix)]
u=np.linalg.solve(H,np.ones(9)); u/=u.sum()
T=np.linalg.solve(H,G[ix,:])
T+=np.outer(u, np.ones(15)-T.sum(axis=0))
q=wc@T.T
dc=wc.sum(axis=2)[:,:,None]*u
v=q-dc
cr=np.array([1,.025,.025])
Es=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,cr)
Ec=np.einsum("ocp,pq,ocq,c->o",dc,H,dc,cr)
Ev=np.einsum("ocp,pq,ocq,c->o",v,H,v,cr)
scale=np.sqrt(np.maximum(Es-Ec,0)/Ev)
qn=dc+scale[:,None,None]*v
En=np.einsum("ocp,pq,ocq,c->o",qn,H,qn,cr)
cross=np.einsum("ocp,pq,ocq,c->o",qn,G[np.ix_(ix,np.arange(15))],wc,cr)
print("Minimum-metric-norm unit-DC kernel:\n",np.round(u.reshape(3,3),5))
print("Outer center-column projection:\n",np.round(T[:,5].reshape(3,3),5))
print("Per-filter [original energy, correction scale, final norm ratio, metric alignment]:")
print(np.round(np.column_stack([Es,scale,En/Es,cross/np.sqrt(En*Es)]),4))
print("DC residual",np.max(abs(qn.sum(axis=2)-wc.sum(axis=2))))

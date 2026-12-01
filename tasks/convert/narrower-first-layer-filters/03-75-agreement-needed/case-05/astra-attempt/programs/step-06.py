# WHY: Measure the proposed kernel transformation in several Fourier metrics, without images or network execution.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
B=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
B/=np.linalg.norm(B,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",B,w).reshape(32,3,15)
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
diff=coords[:,None,:]-coords[None,:,:]
ix=np.flatnonzero(abs(coords[:,1])<=1)
N=512
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def gram(alpha,blur=.15):
    C=np.fft.ifft2((r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    C/=C[0,0]
    return C[diff[:,:,0]%N,diff[:,:,1]%N]
G=gram(3.2); H=G[np.ix_(ix,ix)]
u=np.linalg.solve(H,np.ones(9)); u/=u.sum()
T=np.linalg.solve(H,G[ix,:])
T+=np.outer(u,np.ones(15)-T.sum(axis=0))
q=wc@T.T
dc=wc.sum(axis=2)[:,:,None]*u
v=q-dc
cr=np.array([1,.025,.025])
Es=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,cr)
Ec=np.einsum("ocp,pq,ocq,c->o",dc,H,dc,cr)
Ev=np.einsum("ocp,pq,ocq,c->o",v,H,v,cr)
scale=np.sqrt(np.maximum(Es-Ec,0)/Ev)
qn=dc+scale[:,None,None]*v
print("Norm ratios under alternative metrics: min / median / max")
for alpha in [1.8,2.2,2.6,3.2,3.6,4.0]:
    ga=gram(alpha); ha=ga[np.ix_(ix,ix)]
    for cratio in [.025,.1]:
        cc=np.array([1,cratio,cratio])
        es=np.einsum("ocp,pq,ocq,c->o",wc,ga,wc,cc)
        et=np.einsum("ocp,pq,ocq,c->o",qn,ha,qn,cc)
        ratio=np.sqrt(et/es)
        print(alpha,cratio,np.round([ratio.min(),np.median(ratio),ratio.max()],4))
print("Individual color-component norm ratios at design metric:")
es=np.einsum("ocp,pq,ocq->oc",wc,G,wc)
et=np.einsum("ocp,pq,ocq->oc",qn,H,qn)
print(np.round(np.sqrt(et/es),3))
np.savez("/work/projection_analysis.npz",wc=wc,B=B,coords=coords,ix=ix,G=G,H=H,T=T,u=u,q=qn)

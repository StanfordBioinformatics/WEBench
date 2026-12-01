# WHY: Improve parameter reconstruction with sparse positive factors and construct the folded fourth block.
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,"/work")
from weight_design import *
extra=r'''
def refine_sparse(M,A,P,R,importance,tau=.5,steps=35):
    wt=np.asarray(importance,float)**2
    wt/=np.mean(wt)
    V=np.linalg.lstsq(P*wt[:,None]**.5,A*wt[:,None]**.5,rcond=None)[0]
    K=P.shape[1]; jj,kk=np.triu_indices(K,1)
    best=None
    for it in range(steps):
        norms=np.linalg.norm(V,axis=1)+1e-30
        V=V/norms[:,None]; R=R/norms[:,None]
        G=np.clip(V@V.T,-1,1); H=(1-tau)*G+tau
        C=A@V.T
        single=np.maximum(C,0)**2
        labs=np.argmax(single,axis=1)
        Pn=np.zeros_like(P)
        Pn[np.arange(len(A)),labs]=np.maximum(C[np.arange(len(A)),labs],0)
        bestscore=single[np.arange(len(A)),labs]
        h=H[jj,kk]; den=np.maximum(1-h*h,1e-10)
        p=(C[:,jj]-h*C[:,kk])/den
        q=(C[:,kk]-h*C[:,jj])/den
        score=C[:,jj]*p+C[:,kk]*q
        score[(p<=0)|(q<=0)]=-np.inf
        ix=np.argmax(score,axis=1)
        better=score[np.arange(len(A)),ix]>bestscore
        rr=np.flatnonzero(better)
        Pn[rr]=0
        Pn[rr,jj[ix[rr]]]=p[rr,ix[rr]]
        Pn[rr,kk[ix[rr]]]=q[rr,ix[rr]]
        error=A-Pn@V
        mix=np.sum(Pn,axis=1)**2-np.sum((Pn@V)**2,axis=1)
        obj=np.sum(wt*np.sum(error*error,axis=1)+tau*wt*mix)
        if best is None or obj<best[0]:
            best=(obj,Pn.copy(),R.copy(),V.copy())
        P=Pn
        T=P.T@(wt[:,None]*P)
        D=np.diag(P.T@(wt*P.sum(1)))
        Q=(1-tau)*T+tau*D+1e-9*np.eye(K)
        R=np.linalg.solve(Q,P.T@(wt[:,None]*M))
        V=np.linalg.solve(Q,P.T@(wt[:,None]*A))
    obj,P,R,V=best
    error=A-P@V
    rel=np.sqrt(np.sum(wt[:,None]*error**2)/np.sum(wt[:,None]*A**2))
    return P,R,dict(relative_error=float(rel),
                    mixed_rows=int(np.sum(np.count_nonzero(P,axis=1)>1)),
                    objective=float(obj))

def normalize_coordinates(P,R,anchor,importance,target):
    wt=np.asarray(importance)**2
    Q=P.T@(wt[:,None]*P)+1e-8*np.eye(P.shape[1])
    m=np.linalg.solve(Q,P.T@(wt*anchor))
    m=np.maximum(m,.05)
    R=R*(target/m)[:,None]
    P=P*(m/target)[None,:]
    mm=np.full(P.shape[1],target)
    return P,R,mm,anchor-P@mm
'''
with open("/work/weight_design.py","a") as f:f.write(extra)
exec(extra)
S=np.load("/work/source_weights.npz")
E=np.load("/work/early_stage.npz")
B=np.load("/work/bias_coordinates.npz")
G=np.load("/work/input_geometry.npz")
Old=np.load("/work/three_blocks.npz")
np.savez("/work/three_blocks_hard.npz",**{k:Old[k] for k in Old.files})

mu=G["rgb_mean"]; slope=Old["slope"]; shift=Old["shift"]
ey,ex,rho,white=G["params"][:4]
def proj(w,old,new,axis,ell):
    old=np.asarray(old,float); new=np.asarray(new,float)
    def cv(a,b):
        d=a[:,None]-b[None,:]
        return (1-white)*np.exp(-d*d/(2*ell*ell))+white*(np.abs(d)<1e-10)
    C=cv(new,new); P=np.linalg.solve(C,cv(new,old))
    z=np.linalg.solve(C,np.ones(len(new))); z/=z.sum()
    P+=z[:,None]*(1-P.sum(0))[None,:]
    return np.moveaxis(np.moveaxis(w,axis,-1)@P.T,-1,axis)
def compress(w,b,A,k,imp,anchor,target,seed):
    M=np.c_[w.reshape(len(w),-1),b]
    P,R,hard=coalesce(M,A,k,imp,trials=32,seed=seed)
    P,R,soft=refine_sparse(M,A,P,R,imp,tau=.5,steps=40)
    P,R,m,d=normalize_coordinates(P,R,anchor,imp,target)
    print("stage",seed,"hard/soft parameter error",round(hard["relative_error"],4),
          round(soft["relative_error"],4),"mixed rows",soft["mixed_rows"],
          "coordinate residual",round(float(np.sqrt(np.mean(d*d))),4))
    return P,R,m,d

w1=proj(S["conv1_w"]*slope[None,:,None,None],[-2,-1,0,1,2],[-1,0,1],3,ex)
b1=S["conv1_b"]+np.einsum("oihw,i->o",S["conv1_w"],shift)
pos=np.array([(y,x) for y in range(3) for x in range(3)])
dy=pos[:,None,0]-pos[None,:,0]; dx=pos[:,None,1]-pos[None,:,1]
Csp=(1-white)*np.exp(-.5*((dy/ey)**2+(dx/ex)**2))+white*np.eye(9)
z=np.einsum("oip,ij->ojp",w1.reshape(32,3,9)@np.linalg.cholesky(Csp),np.linalg.cholesky(G["color"]))
A1=np.c_[z.reshape(32,-1),b1+w1.sum((2,3))@mu]
P1,R1,m1,d1=compress(w1,b1,A1,16,E["importance1"],B["anchor1"],.4,201)

w2=project_axis(contract_input(S["conv2_w"],P1),[-2,-1,0,1,2],[-1,0,1],2,ell=1.5)
b2=S["conv2_b"]+B["equation1"]@d1
A2=metric_centered(w2,b2,m1,ell=1.5,scale=.6,bias_scale=.8)
P2,R2,m2,d2=compress(w2,b2,A2,32,E["importance2"],B["anchor2"],.4,202)

ww=contract_input(S["conv3_w"],P2)
w3=np.zeros((96,32,6,6))
for y in range(3):
    for x in range(3):
        w3[:,:,2*y:2*y+2,2*x:2*x+2]+=.25*ww[:,:,y,x,None,None]
for axis in [2,3]:
    w3=project_axis(w3,[-2,-1,0,1,2,3],[-1,0,1],axis,ell=1.4)
pool_offset=Old["pool_offset"]
b3=S["conv3_b"]+B["equation2"]@d2+pool_offset
A3=metric_centered(w3,b3,m2,ell=1.25,scale=.6,bias_scale=.8)
P3,R3,m3,d3=compress(w3,b3,A3,48,E["importance3"],B["anchor3"],.8,203)

# Fixed pooling prior based solely on the spatial support of the 7-tap layers.
counts=np.array([4,5,6,7,7,6,5,4],float)
ap=counts/counts.sum()
def valid_mass(offset):
    return sum(ap[p] for p in range(8) if 0<=p+offset<8)
v3=np.array([valid_mass(d) for d in [-1,0,1]])
v7=np.array([valid_mass(d) for d in [-3,-2,-1,0,1,2,3]])
W4=np.zeros((96,96,3,3))
for group in range(4):
    W4[group*24:(group+1)*24,group*24:(group+1)*24]=S["conv4_w"][group*24:(group+1)*24]
A4=np.eye(96)+np.einsum("oiyx,y,x->oi",W4,v3,v3)
A5=np.einsum("oiyx,x->oi",S["conv5_w"],v7)
residual_slope=.8413447460685429
A4train=np.eye(96)+B["equation3"]
residual_intercept=B["anchor4"]-residual_slope*(A4train@B["anchor3"]+S["conv4_b"])
residual_intercept=np.maximum(residual_intercept,.02)
C=A5@(residual_slope*A4)
b5=S["conv5_b"]+A5@(residual_slope*S["conv4_b"]+residual_intercept)+C@d3
w5=(C@P3)[:,:,None,None]
A5metric=metric_centered(w5,b5,m3,ell=1,scale=.6,bias_scale=.8)
P5,R5,m5,d5=compress(w5,b5,A5metric,16,E["importance5"],B["anchor5"],.4,205)

net=dict(c1_w=R1[:,:-1].reshape(16,3,3,3),c1_b=R1[:,-1],
         c2_w=R2[:,:-1].reshape(32,16,3,3),c2_b=R2[:,-1],
         c3_w=R3[:,:-1].reshape(48,32,3,3),c3_b=R3[:,-1],
         c4_w=R5[:,:-1].reshape(16,48,1,1),c4_b=R5[:,-1])
np.savez("/work/four_blocks.npz",**net,P1=P1,P2=P2,P3=P3,P5=P5,
         m1=m1,m2=m2,m3=m3,m5=m5,d1=d1,d2=d2,d3=d3,d5=d5,
         ap=ap,residual_intercept=residual_intercept,slope=slope,shift=shift)
print("Residual-fold intercept quantiles:",np.quantile(residual_intercept,[0,.25,.5,.75,1]))
print("Saved the four convolutional blocks.")

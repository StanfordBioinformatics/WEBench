# WHY: Construct analytic spatial metrics and inspect weight-only projection losses.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
b=S["conv1_b"]
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.array([6,7,8])
D=w.sum((2,3))
X=np.column_stack([np.ones(32),-D])
coef=np.linalg.lstsq(X,b,rcond=None)[0]
rob=least_squares(lambda a: X@a-b,coef,loss="soft_l1",f_scale=.08).x
print("Bias/DC weight relation: intercept and three coefficients",coef)
print("Robust relation",rob)
print("Residual bias range", (b-X@rob).min(), (b-X@rob).max())

N=256
f=(np.arange(N)+.5)/N*2*np.pi-np.pi
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
diff=pos[:,None,:]-pos[None,:,:]
def metric(exponent,blur):
    power=(r2+(2*np.pi/64)**2)**(-exponent)*np.exp(-blur**2*r2)
    power/=power.sum()
    C=np.empty((15,15))
    for dy,dx in set(map(tuple,diff.reshape(-1,2))):
        z=np.sum(power*np.cos(dy*fy+dx*fx))
        C[(diff[:,:,0]==dy)&(diff[:,:,1]==dx)]=z
    return C
lum=w.sum(axis=1).reshape(32,15)
chroma=w-w.mean(axis=1,keepdims=True)
print("Metrics: exponent, blur, correlations at distance 1/2, norm loss per channel")
for exponent,blur in [(1.0,.35),(1.0,.6),(1.2,.35),(1.2,.6)]:
    C=metric(exponent,blur)
    P=np.linalg.solve(C[np.ix_(keep,keep)],C[keep]).T
    # Enforce DC preservation by ordinary-kriging correction.
    q=np.linalg.solve(C[np.ix_(keep,keep)],np.ones(3))
    P+=(1-P.sum(axis=1))[:,None]*(q/q.sum())[None,:]
    u=np.einsum("ocp,pk->ock",w.reshape(32,3,15),P)
    # Equal-channel common component plus small independent colour components.
    source=np.einsum("op,pq,oq->o",lum,C,lum)+.08*np.einsum("ocp,pq,ocq->o",chroma.reshape(32,3,15),C,chroma.reshape(32,3,15))
    ul=u.sum(axis=1)
    uc=u-u.mean(axis=1,keepdims=True)
    Ct=C[np.ix_(keep,keep)]
    target=np.einsum("op,pq,oq->o",ul,Ct,ul)+.08*np.einsum("ocp,pq,ocq->o",uc,Ct,uc)
    print(exponent,blur,"R1,R2",C[7,8],C[7,9])
    print("source metric norms",np.round(np.sqrt(source),3))
    print("retained norm fraction",np.round(np.sqrt(target/source),3))
    print("projection stencil:\n",np.round(P.reshape(3,5,3),3))
np.savez("/work/spatial_metrics.npz",pos=pos,keep=keep,
         C_luma=metric(1.0,.5),C_chroma=metric(1.2,.65),
         bias_relation=rob)

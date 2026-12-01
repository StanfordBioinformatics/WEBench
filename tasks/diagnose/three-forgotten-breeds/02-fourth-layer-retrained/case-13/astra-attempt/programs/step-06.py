# WHY: Preserve convolutional offsets in static backprojections to test the robustness of class rankings.
import numpy as np
from scipy.special import expit
w=np.load("/work/source_weights.npz"); z=np.load("/work/geometry1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]
K6=w["conv6_w"][:,:,:,0]; K5=w["conv5_w"][:,:,0,:]
b=w["conv4_b"]; s=z["C4"].sum(1)
def gate(v,t):
    if t==0:return v
    if t==100:return np.maximum(v,0)
    axes=tuple(range(1,v.ndim))
    return v*expit(t*v/np.maximum(v.std(axis=axes,keepdims=True),1e-12))
saved={}
for t in [.5,1,2,100]:
    v=gate(F,t)@H
    v=gate(v,t)
    v=np.einsum("jo,oik->jik",v,K6)
    for spatialgate in [False,True]:
        if spatialgate:
            v2=gate(v,t)
        else:
            totals=v.sum(-1,keepdims=True)
            fac=np.divide(gate(totals,t),totals,out=np.zeros_like(totals),where=np.abs(totals)>1e-12)
            v2=v*fac
        a=np.einsum("joh,oik->jihk",v2,K5)
        for boundary in [False,True]:
            edge=1-np.abs(np.arange(7)-3)/8 if boundary else np.ones(7)
            d=np.einsum("jihk,h,k->ji",a,edge,edge)
            d-=d.mean(0); d-=d.mean(1,keepdims=True)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            key=f"t{t}_sp{spatialgate}_bd{boundary}"
            saved[key]=d
            q=b+.65*s; q-=q.mean()
            dots=d@q
            coef=np.linalg.solve(d@d.T+.2*np.eye(16),dots)
            print(key)
            print("dots",np.round(dots,2),"lowest",np.argsort(dots)[:5])
            print("coef",np.round(coef,2),"lowest",np.argsort(coef)[:5])
            print("rayl",np.round(np.einsum("ji,ik,jk->j",d,z["C4"],d),2))
np.savez("/work/spatial_directions.npz",**saved)

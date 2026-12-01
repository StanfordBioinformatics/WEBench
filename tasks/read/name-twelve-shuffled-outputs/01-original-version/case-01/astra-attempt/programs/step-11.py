# WHY: Measure class-associated first-layer coefficient profiles and intrinsic filter color/texture descriptors from weights.
import numpy as np, sys
sys.path.insert(0,"/work")
from kernel_tools import contract
def profiles(W,p):
    def cw(l):
        a=W[f"conv{l}_w"].copy()
        a/=np.linalg.norm(a.reshape(len(a),-1),axis=1)[:,None,None,None]**p
        return a
    pos=lambda x:np.maximum(x,0)
    f=W["fc2_w"]-W["fc2_w"].mean(axis=0)
    t=pos(pos(f)@W["fc1_w"])
    s=np.zeros((8,8));s[3:5,3:5]=.25
    t=t[:,:,None,None]*s
    t=pos(contract(t,cw(6),(128,8,8),pad=(3,0)))
    t=pos(contract(t,cw(5),(96,8,8),pad=(0,3)))
    t=pos(t+contract(t,cw(4),(96,8,8),pad=(1,1),groups=4))
    t=np.repeat(np.repeat(t,2,axis=2),2,axis=3)/4
    t=pos(contract(t,cw(3),(64,16,16),pad=(2,2),dil=2))
    t=contract(t,cw(2),(32,32,32),stride=2,pad=(2,1))
    return t.sum(axis=(2,3)),pos(t).sum(axis=(2,3))
out={}
for p in [0.,.5,1.]:
    raw,positive=profiles(W,p)
    for kind,a in [("raw",raw),("positive",positive)]:
        a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        a-=a.mean(axis=0,keepdims=True)
        a/=np.maximum(np.sqrt((a*a).mean(axis=0,keepdims=True)),1e-6)
        out[f"{p}_{kind}"]=a
A=np.mean(list(out.values()),axis=0)
np.savez("/work/channel_profiles.npz",ensemble=A,**out)
dc=W["conv1_w"].sum(axis=(2,3))
lum=W["conv1_w"].sum(axis=1)
colorfraction=np.linalg.norm(dc,axis=1)/np.sqrt(15)/np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)
print("Color-dominant first-layer filters:")
for k in np.argsort(colorfraction)[::-1][:14]:
    print(k,"DC",dc[k].round(2),"DC fraction",round(colorfraction[k],2),"class profile",A[:,k].round(2))
print("Luminance filters, scaled to integer range -9..9:")
for k in np.argsort(colorfraction)[:18]:
    print(k,np.rint(9*lum[k]/np.max(abs(lum[k]))).astype(int).tolist(),"class profile",A[:,k].round(2))
print("class color descriptors: DC RGB, luminance, red-blue; using color-dominant filters")
d=dc/np.linalg.norm(dc,axis=1,keepdims=True)
d*=colorfraction[:,None]**2
D=A@d
for i in range(12):print(i,D[i].round(3),round(D[i].sum(),3),round(D[i,0]-D[i,2],3))

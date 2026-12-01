# WHY: Check whether the weight-only anomaly survives nuisance-direction controls
# and channel-group jackknifes; no EXECUTE data enters these calculations.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; V=w["conv5_w"][:,:,0,:]
D=A@B@C.sum(2); D/=np.linalg.norm(D,axis=1,keepdims=True)
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
F0=np.einsum("oik,pik->op",V,V)
G0=np.einsum("oik,ojk->ij",C,C)
def fit(F,G,extra=()):
    mats=[G,np.eye(128),np.ones((128,128))]
    for v in extra:
        v=v/np.linalg.norm(v); mats.append(np.outer(v,v))
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0][-16:]
nuisance=[
w["conv5_b"]/np.sqrt(np.diag(F0)),
V.mean((1,2))/np.sqrt(np.diag(F0)),
C.mean((0,2))/np.sqrt(np.diag(G0)),
w["attn_q"]@C.sum(2)]
for n in range(5):
    co=fit(cor(F0),cor(G0),nuisance[:n])
    print("nuisance count",n,np.round(co,3),"lowest",np.argsort(co)[:5])
freq=np.zeros(16,int)
allco=[]
for mode in ["conv5_inputs","conv6_outputs","both"]:
    cs=[]
    for group in range(8):
        ki=np.arange(96)%8!=group if mode!="conv6_outputs" else np.ones(96,bool)
        ko=np.arange(128)%8!=group if mode!="conv5_inputs" else np.ones(128,bool)
        F=cor(np.einsum("oik,pik->op",V[:,ki,:],V[:,ki,:]))
        G=cor(np.einsum("oik,ojk->ij",C[ko,:,:],C[ko,:,:]))
        co=fit(F,G)
        freq[np.argsort(co)[:3]]+=1
        cs.append(co); allco.append(co)
    cs=np.array(cs)
    print(mode,"ranges for units 2,5,6,9,13:",
          np.round(np.stack([cs.min(0),cs.max(0)])[:,[2,5,6,9,13]],3))
print("Counts in bottom three across 24 channel-group omissions:",freq)
np.save("/work/channel_jackknife.npy",allco)

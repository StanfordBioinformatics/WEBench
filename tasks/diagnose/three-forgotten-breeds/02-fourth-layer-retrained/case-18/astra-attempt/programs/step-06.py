# WHY: Build alternative class directions solely from downstream weights and compare their normalization-discrepancy alignments.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
F=z["fc2_w"]-z["fc2_w"].mean(0)
pos=lambda x:np.maximum(x,0)
P=np.eye(96)-np.ones((96,96))/96
r=np.load("/work/bias_residuals.npz")["global"]
out={}
cover=(8-np.abs(np.arange(7)-3))/8
for spatial in ["sum","coverage","center"]:
    if spatial=="sum": c=np.ones(7)
    elif spatial=="coverage": c=cover
    else: c=np.array([0,0,0,1,0,0,0.])
    A=np.einsum("oik,k->oi",z["conv5_w"][:,:,0,:],c)
    B=np.einsum("oik,k->oi",z["conv6_w"][:,:,:,0],c)
    for mode in ["clip","centerclip","gate","sqrtclip","finalclip"]:
        t=F.copy()
        for idx,mat in enumerate([z["fc1_w"],B,A]):
            if mode=="centerclip":
                t=t-t.mean(0)
            if mode=="gate":
                t=t*(0.5+0.5*(t>0))
            elif mode=="sqrtclip":
                t=np.sqrt(pos(t))
            else:
                t=pos(t)
            t=t@mat
        if mode=="finalclip": t=pos(t)
        D=t-t.mean(0)
        D=D/np.linalg.norm(D,axis=1,keepdims=True)
        # Ridge decomposition of a weight-derived discrepancy.
        X=np.c_[np.ones(96),-M.sum(1),D.T]
        penalty=np.zeros((16,18)); penalty[:,2:]=np.eye(16)*np.sqrt(.2)
        cf=np.linalg.lstsq(np.r_[X,penalty],np.r_[b,np.zeros(16)],rcond=None)[0]
        coef=cf[2:]
        gain=np.einsum("ji,ik,jk->j",D,M,D)
        score=D@r
        key=f"{spatial}_{mode}"
        out[key]=D
        print(key,"low discrepancy coefficients",np.argsort(coef)[:6],
              "coef",np.round(coef,2))
        print("  low self-gain",np.argsort(gain)[:6],
              "low alignment",np.argsort(score)[:6])
np.savez("/work/directions_more.npz",**out)

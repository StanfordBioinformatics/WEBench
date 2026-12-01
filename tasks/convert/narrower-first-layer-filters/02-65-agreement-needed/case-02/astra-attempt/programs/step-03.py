# WHY: Compare analytic kernel projections using weight-space quadratic errors only.
# No input examples or network evaluations are used.
import numpy as np

z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
w=z["conv1_w"]
U=m["U"]; pos=m["pos"]; d2=m["d2"]; M=m["M"]
wc=np.einsum("ac,ocuv->oauv",U,w).reshape(32,3,15)
keep=np.where(np.abs(pos[:,1])<=1)[0]
p=m["padding_averaged"]
print("L/RG/YB spatial moments [DC, horizontal, vertical]:")
mom=np.stack([np.ones(15),pos[:,1],pos[:,0]],axis=1)
for i in range(32):
    print(i,np.round(wc[i]@mom,3).tolist())
print("conv2 incoming column norms:",np.round(np.linalg.norm(z["conv2_w"],axis=(0,2,3)),3)
      if False else np.round(np.sqrt((z["conv2_w"]**2).sum(axis=(0,2,3))),3))

def build_cov(pars,mask):
    vl,vr,vb,bl,bc,tl,tc=pars
    return np.array([vl*(1+d2/tl**2)**(-bl),
                     vr*(1+d2/tc**2)**(-bc),
                     vb*(1+d2/tc**2)**(-bc)])*mask

def projection(C,dc=True):
    ws=np.empty((32,3,9))
    P=[]
    for c in range(3):
        K=C[c][np.ix_(keep,keep)]
        T=np.linalg.solve(K,C[c][keep,:]).T
        if dc:
            a=np.linalg.solve(K,np.ones(9))
            T+=(1-T.sum(axis=1))[:,None]*a[None,:]/a.sum()
        ws[:,c]=wc[:,c]@T
        P.append(T)
    norm0=np.einsum("oci,cij,ocj->o",wc,C,wc)
    embed=np.zeros_like(wc);embed[:,:,keep]=ws
    err=wc-embed
    norm1=np.einsum("oci,cij,ocj->o",embed,C,embed)
    e=np.einsum("oci,cij,ocj->o",err,C,err)
    return ws,np.array(P),norm0,norm1,e

for name,pars,mask in [
    ("inferred_interior",p,np.ones_like(M)),
    ("inferred_padding",p,M),
    ("moderate_smoothness",np.array([4.66,.081,.042,.0646,.25,1.15,2.0]),M)]:
    C=build_cov(pars,mask)
    ws,P,n0,n1,e=projection(C)
    print("\n",name)
    print("left outside position (row 0,col -2) mapping, luminance:")
    print(np.round(P[0,5].reshape(3,3),3))
    print("same mapping, chrominance:")
    print(np.round(P[1,5].reshape(3,3),3))
    print("relative coefficient error:",np.round(np.sqrt(e/n0),3))
    print("retained metric norm:",np.round(np.sqrt(n1/n0),3))
    print("target largest coefficient:",np.max(np.abs(ws)))
    print("mean squared relative error:",np.mean(e/n0))
np.savez("/work/projection_geometry.npz",keep=keep)

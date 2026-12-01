# WHY: Test the same weight-alignment hypothesis using conv4 spatial frequencies,
# separate residual groups, and different downstream weight contractions.
import numpy as np
w=np.load("/work/weights.npz")
C4=w["conv4_w"]
maps=np.load("/work/weight_maps.npz")
A=np.load("/work/conv4_sum.npy")
def white(B,p):
    B=B-B.mean(axis=0)
    U,s,V=np.linalg.svd(B,full_matrices=False)
    return (U*np.where(s>1e-8,s**(1-p),0))@V
def norm(B):
    return B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-15)
def diag(B,A):
    return np.einsum("ji,ik,jk->j",B,A,B)
for m in ["linear","backrelu","backpos"]:
    B=norm(white(maps[m],.75))
    print("\n",m,"whiten .75")
    pieces=[]
    for g in range(4):
        sl=slice(g*24,(g+1)*24)
        pieces.append(np.einsum("ji,ik,jk->j",B[:,sl],A[sl,sl],B[:,sl]))
    print("groupwise contributions (rows=classes):")
    print(np.round(np.array(pieces).T,3))
    for decay in [0,0.25,0.5,1]:
        As=np.zeros((96,96))
        for g in range(4):
            sl=slice(g*24,(g+1)*24)
            spatial=np.full((3,3),decay**2)
            spatial[1,:]=decay; spatial[:,1]=decay; spatial[1,1]=1
            As[sl,sl]=(C4[sl]*spatial).sum(axis=(2,3))
        s=diag(B,As)
        print("neighbor-weight",decay,"self",np.round(s,3),"lowest",np.argsort(s)[:6])
# Exact spatial contractions for the linear downstream weight path, evaluated in Fourier coordinates.
F=(w["fc2_w"]-w["fc2_w"].mean(axis=0))@w["fc1_w"]
scores={}
for maxfreq in [np.pi/8,np.pi/4,np.pi/2,np.pi]:
    vals=[]
    for fy in np.linspace(-maxfreq,maxfreq,7):
        for fx in np.linspace(-maxfreq,maxfreq,7):
            c6=np.einsum("oih,h->oi",w["conv6_w"][:,:,:,0],np.exp(-1j*fy*np.arange(-3,4)))
            c5=np.einsum("oiw,w->oi",w["conv5_w"][:,:,0,:],np.exp(-1j*fx*np.arange(-3,4)))
            B=F@c6@c5
            U,s,V=np.linalg.svd(B,full_matrices=False)
            B=(U*np.where(s>1e-8,s**.25,0))@V
            B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-15)
            af=np.zeros((96,96),complex)
            sp=np.exp(-1j*(fy*np.arange(-1,2)[:,None]+fx*np.arange(-1,2)[None,:]))
            for g in range(4):
                sl=slice(g*24,(g+1)*24)
                af[sl,sl]=np.einsum("oihw,hw->oi",C4[sl],sp)
            vals.append(np.einsum("ji,ik,jk->j",B,af,B.conj()).real)
    scores[str(maxfreq)]=np.mean(vals,axis=0)
    print("Fourier radius",maxfreq,"self",np.round(scores[str(maxfreq)],3),
          "lowest",np.argsort(scores[str(maxfreq)])[:8])
np.savez("/work/frequency_scores.npz",**scores)

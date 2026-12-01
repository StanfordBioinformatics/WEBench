# WHY: Measure weight-only class alignments, spatial structure, and adjacent-layer norm balance.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=W["fc2_w"]; A=A-A.mean(axis=0)
F=W["fc1_w"]; C=W["conv5_w"][:,:,0,:]; B=W["conv6_w"][:,:,:,0]
P=A@F; Q=P@B.sum(axis=2); R=Q@C.sum(axis=2)
print("class; Q sum; R sum; Q@conv5_b; P@conv6_b; A@fc1_b")
print(np.c_[np.arange(12),Q.sum(axis=1),R.sum(axis=1),Q@W["conv5_b"],P@W["conv6_b"],A@W["fc1_b"]])
Cn=C.reshape(128,-1); Bn=B.transpose(1,0,2).reshape(128,-1)
print("C5 in-norm / C6 out-norm correlation",np.corrcoef(np.linalg.norm(Cn,axis=1),np.linalg.norm(Bn,axis=1))[0,1])
print("conv5 norm range",np.percentile(np.linalg.norm(Cn,axis=1),[0,10,25,50,75,90,100]))
print("conv6 input norm range",np.percentile(np.linalg.norm(Bn,axis=1),[0,10,25,50,75,90,100]))
print("class vs incoming/outgoing-energy imbalance")
for power in [0,1,2]:
    N=Cn/(np.linalg.norm(Cn,axis=1)[:,None]**power)
    def rowscore(M):
        return np.linalg.norm(Q@M,axis=1)/np.linalg.norm(Q,axis=1)
    print(power,rowscore(N))
print("Conv5 per-offset mean, norm",np.c_[C.mean(axis=(0,1)),np.linalg.norm(C.reshape(-1,7),axis=0)])
print("Conv5 offset covariance")
print(np.corrcoef(C.reshape(-1,7).T))
print("Conv5 class-by-offset channel sums")
print(Q@C.sum(axis=1))
print("class conv5 DC/frequency norm ratios")
for t in range(4):
    v=np.cos(np.pi*(np.arange(7)+.5)*t/7)
    M=np.einsum("ois,s->oi",C,v)
    print(t,np.linalg.norm(Q@M,axis=1)/np.linalg.norm(Q,axis=1))
print("class means with row-normalized conv6 and conv5")
for cmode in ["raw","unitrow"]:
    c=C if cmode=="raw" else C/np.linalg.norm(Cn,axis=1)[:,None,None]
    for bmode in ["raw","unitrow"]:
        b=B if bmode=="raw" else B/np.linalg.norm(B.reshape(128,-1),axis=1)[:,None,None]
        q=P@b.sum(axis=2)
        print(cmode,bmode,"C5-sum", (q@c.sum(axis=2)).sum(axis=1)/np.linalg.norm(q,axis=1),
              "b5",q@W["conv5_b"]/np.linalg.norm(q,axis=1))

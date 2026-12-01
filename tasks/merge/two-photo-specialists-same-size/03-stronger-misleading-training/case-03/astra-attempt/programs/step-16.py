# WHY: Estimate a feature-centering coefficient from BASE weight/bias relations and compute algebraic suppression scores.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
t=(8-np.abs(np.arange(7)-3))/8
C0=W["base_conv6_w"][:,:,:,0]
for label,tap in [("full",np.ones(7)),("padding-aware",t)]:
    s=np.einsum("oik,k->o",C0,tap)
    b=W["base_conv6_b"]
    alpha=-np.dot(s,b)/np.dot(s,s)
    residual=b+alpha*s
    print(label,"alpha",alpha,"bias residual RMS",np.sqrt(np.mean(residual**2)),
          "bias RMS",np.sqrt(np.mean(b*b)))
alpha=-np.dot(np.einsum("oik,k->o",C0,t),W["base_conv6_b"])/np.dot(np.einsum("oik,k->o",C0,t),np.einsum("oik,k->o",C0,t))
saved={"alpha":np.array(alpha)}
for p in ["A","B"]:
    C=W[p+"_conv6_w"][:,:,:,0]
    score=W[p+"_conv6_b"]+alpha*np.einsum("oik,k->o",C,t)
    carrier=np.maximum(score,0)
    hscore=W[p+"_fc1_b"]+W[p+"_fc1_w"]@carrier
    saved[p+"_conv6_score"]=score
    saved[p+"_carrier"]=carrier
    saved[p+"_fc1_score"]=hscore
    print("\n",p,"conv6 scores sorted [index,score]")
    ix=np.argsort(score)
    print(np.c_[ix,score[ix]])
    print("positive carrier channels",np.c_[np.where(carrier>0)[0],carrier[carrier>0]])
    print("fc1 carrier-coupling scores sorted [index,score]")
    ix=np.argsort(hscore)
    print(np.c_[ix,hscore[ix]])
np.savez("/work/centering_scores.npz",**saved)

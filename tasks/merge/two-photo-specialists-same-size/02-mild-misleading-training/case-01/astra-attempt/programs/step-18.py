# WHY: Compute weight-only saliency for compact branch extraction, and report diagnostic activity without using it to fit weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.load("/work/pass_3.npz")
for pre in ["A","B"]:
    f=W[pre+"_fc1_w"]; b=W["base_fc1_w"]
    norm=np.linalg.norm(f,axis=1); base=np.linalg.norm(b,axis=1)
    gain=norm**2-base**2
    head=W[pre+"_fc2_w"]; head=head-head.mean(0)
    hs=np.linalg.norm(head,axis=0)
    print("\n",pre,"fc1 sorted norm growth: index, growth, norm-ratio, head-norm, diagnostic mean")
    for i in np.argsort(gain):
        print(i,*np.round([gain[i],norm[i]/base[i],hs[i],p[pre+"__fc1"][:,i].mean()],3))
    keep=np.argsort(gain)[-64:]
    col=np.linalg.norm(f[keep],axis=0)
    colbase=np.linalg.norm(b[keep],axis=0)
    cg=col**2-colbase**2
    delta=np.linalg.norm((f-b)[keep],axis=0)
    print(pre,"conv6 downstream active-row saliency: idx, col-growth, col-norm, delta, diagnostic mean")
    for i in np.argsort(cg):
        print(i,*np.round([cg[i],col[i],delta[i],p[pre+"__pooled"][:,i].mean()],3))

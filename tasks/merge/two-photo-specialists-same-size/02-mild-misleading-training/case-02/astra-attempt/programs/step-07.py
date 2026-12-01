# WHY: Derive suppression directions from weight updates and inspect signed weight alignments, not network activations.
import numpy as np
for pre in ["A","B"]:
    F=W[pre+"_fc1_w"]; D=F-W["base_fc1_w"]
    C=W[pre+"_conv6_w"].reshape(128,-1)
    DC=C-W["base_conv6_w"].reshape(128,-1)
    lowrows=np.argsort(np.linalg.norm(D,axis=1))[:64]
    lowcols=np.argsort(np.linalg.norm(D,axis=0))[:64]
    vf=-D[lowrows].mean(0)
    vc=-DC[lowcols].mean(0)
    vf=np.maximum(vf,0); vf/=np.linalg.norm(vf)
    vc=np.maximum(vc,0); vc/=np.linalg.norm(vc)
    fs=F@vf
    cs=C@vc
    print("\n",pre,"positive weight-derived fc1 direction")
    print([(int(i),round(float(vf[i]),4)) for i in np.argsort(vf)[-20:][::-1]])
    print("fc1 alignments: index, signed alignment, delta norm, head centered norm")
    hn=np.linalg.norm(W[pre+"_fc2_w"]-W[pre+"_fc2_w"].mean(0),axis=0)
    for i in np.argsort(fs)[::-1]:
        print(i,*np.round([fs[i],np.linalg.norm(D[i]),hn[i]],4))
    print("conv6 alignment summary",np.round(np.quantile(cs,[0,.1,.25,.5,.75,.9,1]),4))
    print("conv6 alignments: index, signed alignment, bias, fc1 column delta norm")
    for i in np.argsort(cs)[::-1]:
        print(i,*np.round([cs[i],W[pre+"_conv6_b"][i],np.linalg.norm(D[:,i])],4))

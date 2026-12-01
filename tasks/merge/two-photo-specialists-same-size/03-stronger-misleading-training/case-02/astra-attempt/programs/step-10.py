# WHY: Compute weight-only scores for a fixed-width split, including residual updates after removing a common negative direction.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for s in ["A","B"]:
    print("\n",s)
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    # Uniform downward movement is a candidate signature of suppressed channels.
    mean=d.mean(1)
    residual=np.linalg.norm(d-mean[:,None],axis=1)
    cosine=-d.sum(1)/(np.linalg.norm(d,axis=1)*np.sqrt(d.shape[1]))
    print("c6 residual sorted",np.sort(residual))
    print("c6 suppression cosine sorted",np.sort(cosine))
    print("c6 residual smallest64",np.argsort(residual)[:64])
    print("c6 cosine largest64",np.argsort(cosine)[-64:])
    f=W[s+"_fc1_w"]
    fd=f-W["base_fc1_w"]
    fn=np.linalg.norm(f,axis=1)
    dn=np.linalg.norm(fd,axis=1)
    hn=np.linalg.norm(W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0),axis=0)
    print("fc1 final rownorm sorted",np.sort(fn))
    print("fc1 delta rownorm sorted",np.sort(dn))
    print("fc1 headnorm sorted",np.sort(hn))
    print("fc1 final-minus-base norm2 sorted",np.sort((f*f).sum(1)-(W["base_fc1_w"]**2).sum(1)))
    print("fc1 weight-summary rows [index, finalnorm, deltanorm, headnorm]")
    for i in range(128):
        print(i,*np.round([fn[i],dn[i],hn[i]],4))

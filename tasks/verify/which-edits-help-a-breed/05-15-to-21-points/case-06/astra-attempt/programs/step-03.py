# WHY: Analyze edit directions against weight-derived feature structure; no activations are computed.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,15,19,10,4,6,3,12,1,17]
dead=np.all(A<=0,axis=1)&(b<=0)
print("fc1 bias:",np.round(b,3))
print("fc1 row norm:",np.round(np.linalg.norm(A,axis=1),3))
print("certified dead indices:",np.flatnonzero(dead))
print("fc1 positive fractions:",np.round(np.mean(A>0,axis=1),2))
print("fc2 column mean range:",F.mean(0).min(),F.mean(0).max())
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]; cent=F[c]-F.mean(0)
    print("\nEDIT",j,"class",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        cor=F@v/np.linalg.norm(F,axis=1)/np.linalg.norm(v)
        print(" row",r,"sum",v.sum(),"dot fc1_b",v@b,
              "align own",cor[c],"align row",cor[r],
              "top abs indices",np.argsort(-abs(v))[:12].tolist())
        print(" class cosines",np.round(cor,3))
        print("linear composed norm",np.linalg.norm(v@A),"v norm",np.linalg.norm(v))
    print("centered target alignment",d@cent/np.linalg.norm(d)/np.linalg.norm(cent))
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),4))

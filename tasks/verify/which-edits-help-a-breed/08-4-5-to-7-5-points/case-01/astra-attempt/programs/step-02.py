# WHY: Analyze weight alignments and possible inactive head units; no input-specific activations are computed.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"])
targets=[8,17,3,15,19,14,18,1,16,2]
E=np.stack([W[f"edit{j}_dw"] for j in range(10)])
score=np.linalg.norm(E,axis=(0,1))
print("fc1 row-positive counts",np.sum(F>0,axis=1))
print("fc1 row norms",np.round(np.linalg.norm(F,axis=1),4))
print("fc2 column norms",np.round(np.linalg.norm(A,axis=0),4))
print("always inactive given g>=0:",np.where((F.max(axis=1)<=0)&(fb<=0))[0])
print("columns with largest edit magnitudes:")
for k in np.argsort(score)[::-1][:35]:
    print(k,"edits norm",round(score[k],5),"fc1 norm/min/max/bias",np.round([np.linalg.norm(F[k]),F[k].min(),F[k].max(),fb[k]],5),
          "fc2 norm",round(np.linalg.norm(A[:,k]),5))
for j,c in enumerate(targets):
    print("\nEDIT",j)
    for r in np.where(np.linalg.norm(E[j],axis=1)>0)[0]:
        d=E[j,r]
        cor=A@d/(np.linalg.norm(A,axis=1)*np.linalg.norm(d))
        beta=np.linalg.lstsq(A.T,d,rcond=None)[0]
        res=d-beta@A
        print("row",r,"cos own/target",cor[r],cor[c],"top align",[(int(i),round(cor[i],4)) for i in np.argsort(abs(cor))[-5:][::-1]])
        print("output span residual fraction",np.linalg.norm(res)/np.linalg.norm(d),"beta",np.round(beta,4))
        print("largest edit coordinates",[(int(k),round(d[k],5)) for k in np.argsort(abs(d))[-12:][::-1]])

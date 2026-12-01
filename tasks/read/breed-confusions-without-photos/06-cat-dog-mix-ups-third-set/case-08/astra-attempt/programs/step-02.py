# WHY: Measure label-direction geometry and channel alignments from weights alone.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
def show(name,M):
    M=M-M.mean(0)
    C=M@M.T
    print(name,"norms",np.linalg.norm(M,axis=1))
    print(C/np.sqrt(np.maximum(np.outer(np.diag(C),np.diag(C)),1e-30)))
    U,s,V=np.linalg.svd(M,full_matrices=False)
    print("singular",s)
    print("first two label directions\n",U[:,:2])
show("fc2@fc1",F@A)
show("fc2@fc1@conv6 spatial sum",F@A@W["conv6_w"].sum((2,3)))
show("fc2@fc1@conv6 flattened",F@A@W["conv6_w"].reshape(128,-1))
D=F@A
for u in range(8):
    ids=np.argsort(D[u]-D.mean(0))[-12:][::-1]
    print("label",u,"top g channel indices",ids,"coeffs",(D[u]-D.mean(0))[ids],
          "conv6 bias",W["conv6_b"][ids],"attn",W["attn_q"][ids])

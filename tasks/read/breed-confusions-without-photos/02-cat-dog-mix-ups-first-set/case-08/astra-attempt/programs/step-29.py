# WHY: Analyze pair support in head weight columns; no network evaluation or behavior fitting.
import numpy as np
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=D["fc2_w"]
A=F-F.mean(axis=0,keepdims=True)
B=A@D["fc1_w"]
for name,H in [("fc2",A),("fc2_fc1",B)]:
    order=np.argsort(H,axis=0)
    counts=np.zeros((8,8))
    strengths=np.zeros((8,8))
    for k in range(H.shape[1]):
        a,b=order[-2:,k]
        margin=H[b,k]-H[order[-3,k],k]
        counts[a,b]+=1;counts[b,a]+=1
        strengths[a,b]+=margin**2; strengths[b,a]+=margin**2
    print(name,"top-two counts:\n",counts.astype(int))
    print(name,"top-two weighted support:\n",strengths/strengths.max())
    print("Candidate first-group edge contrasts:")
    for a,b in [(0,7),(1,2),(0,2),(1,7)]:
        v=np.minimum(H[a],H[b])-np.max(np.delete(H,[a,b],axis=0),axis=0)
        idx=np.argsort(v)[-8:][::-1]
        print((a,b),"largest pair-exclusive margins",np.round(v[idx],4),
              "columns",idx)
    x=H[0]-H[1]; y=H[2]-H[7]
    print("Contrast norms and cosine:",np.linalg.norm(x),np.linalg.norm(y),
          x@y/(np.linalg.norm(x)*np.linalg.norm(y)))

# WHY: Examine spatial and colour structure of weights, without computing activations for any input.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
v=np.einsum("ac,ocij->oaij",Q,w)
e=np.sum(v*v,axis=(2,3))
next_norm=np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3)))
print("filter: luminance/R-B/R-2G+B energy, next-layer norm")
for o in range(32):
    print(o, np.round(e[o],3), round(next_norm[o],3))
for o in [0,1,2,6,7,8,14,16,22,23,27,28]:
    print("\nFILTER",o)
    for j,name in enumerate(["luminance","R-B","R-2G+B"]):
        print(name, np.round(v[o,j],3))
print("\nMean spatial covariance of filters by colour component:")
for j in range(3):
    a=v[:,j].reshape(32,15)
    print(j, "horizontal lag products", [float(np.sum(v[:,j,:,:5-k]*v[:,j,:,k:])) for k in range(5)])
print("\nCross-filter cosine pairs above .5:")
wf=w.reshape(32,-1)
cos=wf@wf.T/np.linalg.norm(wf,axis=1)[:,None]/np.linalg.norm(wf,axis=1)[None,:]
for i in range(32):
    for j in range(i):
        if abs(cos[i,j])>.5:
            print(i,j,round(cos[i,j],3))

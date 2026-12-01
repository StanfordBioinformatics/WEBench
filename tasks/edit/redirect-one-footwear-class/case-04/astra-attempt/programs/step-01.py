# WHY: Inspect supplied weight tensors and output-layer structure, without evaluating any inputs.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W.keys()})
w3=np.asarray(W['W3'])
print("W3 row means",w3.mean(1))
print("W3 row norms",np.linalg.norm(w3,axis=1))
print("b3",W['b3'])
print("edit_spec",W['edit_spec'])
for cls in [5,7,9]:
    ix=np.argsort(w3[cls]-np.mean(w3,axis=0))[-25:][::-1]
    print("class",cls,[(int(i),round(float(w3[cls,i]),3),int(np.argmax(w3[:,i]))) for i in ix])

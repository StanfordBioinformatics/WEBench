# WHY: Summarize EXECUTE measurements; compute unchanged-head statistics for context.
import numpy as np
from scipy.special import softmax
z=np.load("/work/weights.npz")
def read(i):
    f=np.load(f"/work/pass_{i}.npz")
    if i==1:print("Saved result keys:",f.files)
    return f[f.files[0]]
P=np.stack([read(i) for i in range(1,9)])
T=np.stack([read(i) for i in range(9,17)])
print("j: own portrait wins, own mean margin, own max margin, portrait total wins, texture wins, overall max probability, head norm, bias")
for j in range(16):
    p=P[:,j,:]
    other=np.max(np.delete(p,j,axis=1),axis=1)
    allout=np.concatenate([P.reshape(-1,16),T.reshape(-1,16)])
    print(j, int(np.sum(p.argmax(1)==j)),round(np.mean(p[:,j]-other),2),round(np.max(p[:,j]-other),2),
          int(np.sum(P.argmax(2)==j)),int(np.sum(T.argmax(2)==j)),round(softmax(allout,axis=1)[:,j].max(),3),
          round(np.linalg.norm(z["fc2_w"][j]),3),round(z["fc2_b"][j],3))
M=P.mean(0)
print("Portrait mean logits, rowwise centered:")
print(np.round(M-M.mean(1,keepdims=True),1))
print("Diagonal selectivity: class-logit on own portraits minus other portraits")
print(np.round((np.diag(M)-M.mean(0))*16/15,2))
np.savez("/work/probe_results.npz",portraits=P,textures=T)

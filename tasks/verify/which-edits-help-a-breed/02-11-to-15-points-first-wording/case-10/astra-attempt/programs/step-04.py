# WHY: Compute additional weight-only alignments, including support patterns and directions from final-layer parameters.
import numpy as np
from scipy.special import ndtr
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["conv6_w"]); cb=np.asarray(W["conv6_b"])
targets=[14,11,2,13,1,3,17,16,12,19]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("conv6 bias",cb)
print("conv6 filter norms",np.linalg.norm(C.reshape(128,-1),axis=1))
print("attn_q",W["attn_q"])
print("fc1 row sum diagnostics: dot with positive row sum and smooth positive-part variants")
m=F.sum(axis=1)
s=np.linalg.norm(F,axis=1)
dirs=[np.maximum(m,0)]
for r in [.25,.5,1.,2.,4.]:
    sd=r*s; z=m/sd
    dirs.append(sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)+m*ndtr(z))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[k]
        print(j,k,"align",np.round([d@v for v in dirs],5),
              "support >.01",np.flatnonzero(abs(d)>.01))
print("small coordinate coefficients")
inds=[2,10,26,28,35,45,46,54,55,57,62,72,76,80,81,83,85,88,96,107,108,114]
for j,c in enumerate(targets):
    print(j,np.asarray(W[f"edit{j}_dw"])[c,inds])
print("head alignments from conv6 filter norm and positive bias directions")
for label,v in [("filter_norm",np.linalg.norm(C.reshape(128,-1),axis=1)),("bias_positive",np.maximum(cb,0)),
                ("attention_positive",np.maximum(np.asarray(W["attn_q"]),0))]:
    v=v/np.mean(v)
    p=F@v
    u=np.maximum(p,0)
    print(label,[(j, np.round(np.asarray(W[f"edit{j}_dw"])[np.flatnonzero(np.linalg.norm(np.asarray(W[f"edit{j}_dw"]),axis=1)>0)]@u,4)) for j in range(10)])

# WHY: Form class-to-filter weight products and characterize first-layer filters;
# these are algebraic summaries of parameters, with no network evaluation.
import numpy as np
A=[np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)]
A4=np.zeros((96,96))
for o in range(96):
    A4[o,(o//24)*24:(o//24+1)*24]=A[3][o]
A[3]=np.eye(96)+A4
F=np.asarray(W["fc2_w"])
H=F@W["fc1_w"]
print("effective head cosine")
Hc=H-H.mean(0)
print(np.round(Hc@Hc.T/np.outer(np.linalg.norm(Hc,axis=1),np.linalg.norm(Hc,axis=1)),3))
C=np.asarray(W["conv1_w"])
dc=C.sum(axis=(2,3))
ac=np.sqrt(((C-C.mean(axis=(2,3),keepdims=True))**2).sum(axis=(1,2,3)))
print("filter index, DC-RGB, spatial-AC norm, bias")
for i in range(32):
    print(i,np.round(dc[i],3),round(float(ac[i]),3),round(float(W["conv1_b"][i]),3))
for method in ("signed","positive_backward","positive_edges"):
    T=H.copy()
    for M in A[:0:-1]:
        if method=="positive_backward":
            T=np.maximum(T,0)@M
        elif method=="positive_edges":
            T=T@np.maximum(M,0)
        else:
            T=T@M
        T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-30
    print("\nmethod",method)
    print("DC RGB product",np.round(T@dc,3))
    for j in range(8):
        ix=np.argsort(T[j])
        print(j,"low",[(int(i),round(float(T[j,i]),3)) for i in ix[:5]],
              "high",[(int(i),round(float(T[j,i]),3)) for i in ix[-6:][::-1]])
np.savez("/work/weight_summaries.npz",A1=A[0],A2=A[1],A3=A[2],A4=A[3],A5=A[4],A6=A[5],H=H,dc=dc,ac=ac)

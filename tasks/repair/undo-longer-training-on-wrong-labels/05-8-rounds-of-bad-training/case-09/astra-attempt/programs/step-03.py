# WHY: Compare adjacent-layer Gram matrices and their spectral alignment, using weights only.
import numpy as np
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"])
C=np.array(W["conv6_w"]).reshape(128,-1)
C5=np.array(W["conv5_w"]).reshape(128,-1)
def corrgram(X,Y):
    n=len(X); z=~np.eye(n,dtype=bool)
    return np.corrcoef(X[z],Y[z])[0,1]
def normgram(X):
    return X/np.sqrt(np.outer(np.diag(X),np.diag(X)))
GA=A.T@A; GC=C@C.T
print("Gram off-diagonal correlations",corrgram(GA,GC),corrgram(normgram(GA),normgram(GC)))
print("A column means",np.round(A.mean(0),3))
print("C row norms",np.round(np.linalg.norm(C,axis=1),3))
print("C bias",np.round(W["conv6_b"],3))
print("attn",np.round(W["attn_q"],3))
for name,G in [("conv6",GC),("conv6 cosine",normgram(GC)),("fc1 input",GA),("fc1 output",A@A.T),("fc2",B.T@B)]:
    l,Q=np.linalg.eigh(G); l=l[::-1]; Q=Q[:,::-1]
    print(name,"top eig",np.round(l[:20],4))
    if "conv6" in name:
        for d in [5,8,12,20]:
            lA,QA=np.linalg.eigh(GA); QA=QA[:,-d:]
            print(" overlap top",d,np.sum((Q[:,:d].T@QA)**2)/d)
print("fc1 output/fc2 gram",corrgram(A@A.T,B.T@B),corrgram(normgram(A@A.T),normgram(B.T@B)))
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
Bc=B.copy()
Bc[S]-=B[S].mean(0)
for label,F in [("source",B),("S centered",Bc),("all centered",B-B.mean(0))]:
 print(label,"norm B*A rows",np.round(np.linalg.norm(F@A,axis=1),3))
 print(label,"cosine B*A\n",np.round(np.corrcoef(F@A),2))
np.savez("/work/head_stats.npz",A=A,B=B,C=C)

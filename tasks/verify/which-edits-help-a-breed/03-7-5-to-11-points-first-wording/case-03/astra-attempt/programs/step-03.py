# WHY: Compare edits with weight-derived class directions and head geometry, without evaluating activations.
import numpy as np
F=np.asarray(W["fc2_w"]); C=F-F.mean(axis=0)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
breeds=[17,13,2,7,18,4,0,12,14,8]
norm=np.linalg.norm(C,axis=0)
G=A@A.T
rn=np.sqrt(np.diag(G))
cos=np.clip(G/np.outer(rn,rn),-1,1)
K=np.outer(rn,rn)*(np.sqrt(np.maximum(0,1-cos*cos))+(np.pi-np.arccos(cos))*cos)/(2*np.pi)
Kc=K-np.outer(rn,rn)/(2*np.pi)
metrics={}
for p in [0,1,2,3,4]:
    metrics[f"Cnorm{p}"]=C*norm[None,:]**p
    metrics[f"Cposnorm{p}"]=np.maximum(C,0)*norm[None,:]**p
metrics["Gram"]=C@G
metrics["angular"]=C@Kc
for power in [0.5,1,2,4]:
    v,s,_=np.linalg.svd(A)
    M=(v*(s**(2*power)))@v.T
    metrics[f"Gram^{power}"]=C@M
print("Metric: target-row, rival-row, target-minus-rival dot products (each direction unit norm)")
for name,dirs in metrics.items():
    out=[]
    for j,c in enumerate(breeds):
        D=np.asarray(W[f"edit{j}_dw"])
        d=dirs[c]; d=d/np.linalg.norm(d)
        rivals=np.flatnonzero(np.linalg.norm(D,axis=1)>0); rivals=rivals[rivals!=c]
        v1=D[c]@d
        v2=D[rivals[0]]@d if len(rivals) else 0
        out.append((round(v1,4),round(v2,4),round(v1-v2,4)))
    print(name,out)
print("\nCorrelations of edit vectors with fixed weight summaries:")
summaries=np.array([np.ones(128),a,A.sum(axis=1),np.linalg.norm(A,axis=1),np.linalg.norm(C,axis=0),F.sum(axis=0)])
for j,c in enumerate(breeds):
    D=np.asarray(W[f"edit{j}_dw"])
    print(j,[(int(r),np.round(summaries@D[r]/(np.linalg.norm(summaries,axis=1)*np.linalg.norm(D[r])),4).tolist()) for r in np.flatnonzero(np.linalg.norm(D,axis=1))])
print("\nSingle-row edit normalized coordinate details [k,Ctarget,Dtarget,normC,rowsumA]:")
for j in [1,7,8,9]:
    c=breeds[j];d=np.asarray(W[f"edit{j}_dw"])[c]
    ix=np.argsort(abs(d))[::-1][:20]
    print(j,np.round(np.array([ix,C[c,ix],d[ix],norm[ix],A.sum(axis=1)[ix]]).T,5))

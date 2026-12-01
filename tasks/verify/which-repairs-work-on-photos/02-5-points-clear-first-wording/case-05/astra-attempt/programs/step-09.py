# WHY: Compare within-group class-contrast geometry using only head-row norms, angles, and weight products.
import numpy as np
from itertools import combinations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"];D1=z["D1"];D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
def ker(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    p=nx[:,None]*ny[None,:]
    c=np.clip(X@Y.T/np.maximum(p,1e-30),-1,1); t=np.arccos(c)
    return p*(np.sin(t)+(np.pi-t)*c-1)/(2*np.pi)
pairs=list(combinations([1,3,4],2))+list(combinations([2,8,10],2))+list(combinations([6,9,11],2))
C=np.zeros((len(pairs),12))
for k,(i,j) in enumerate(pairs): C[k,i]=1;C[k,j]=-1
T=[C@a[:,:128] for a in H2]
KK=[[ker(x,y) for y in H1] for x in H1]
norms=np.array([np.sqrt(np.maximum(np.sum((t@KK[i][i])*t,axis=1),0)) for i,t in enumerate(T)])
for ref in [0,8,11]:
    print("\nReference",names[ref],"pair order",pairs)
    for i in range(len(names)):
        dots=np.sum((T[i]@KK[i][ref])*T[ref],axis=1)
        cor=dots/(norms[i]*norms[ref])
        ratios=norms[i]/norms[ref]
        print(names[i],"pair correlations",cor,"norm ratios",ratios)
# Projection of each centered head change onto the common B repair in this weight kernel.
P=np.eye(12)-np.ones((12,12))/12
G=np.empty((len(names),len(names)))
for i in range(len(names)):
    for j in range(len(names)):
        U=P@H2[i][:,:128];V=P@H2[j][:,:128]
        G[i,j]=np.sum((U@KK[i][j])*V)+(P@H2[i][:,-1])@(P@H2[j][:,-1])
axis2=G[11,11]+G[0,0]-2*G[11,0]
print("\nProjection of head change onto Bfull-minus-source")
for i,n in enumerate(names):
    dot=G[i,11]-G[i,0]-G[0,11]+G[0,0]
    delta2=G[i,i]+G[0,0]-2*G[i,0]
    t=dot/axis2
    print(n,"coefficient",t,"orthogonal norm",np.sqrt(max(0,delta2-t*t*axis2)))

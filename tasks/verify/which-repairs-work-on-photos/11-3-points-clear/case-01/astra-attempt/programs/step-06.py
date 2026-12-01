# WHY: Compare head weight products and class-contrast geometry against the float32 endpoint; no inputs, activations, or logits are evaluated.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
BH=np.load("/work/head_endpoint_fc2.npy")
AH=A+D1[5]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
P=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for group in groups: G[np.ix_(group,group)]=.25
C=np.eye(12)-G
def path(A,B):
    M=B[:,:-1]@A
    M[:,-1]+=B[:,-1]
    return M
TH=path(AH,BH)
for j in [-1]+list(range(10)):
    Aj=A if j<0 else A+D1[j]
    Bj=B if j<0 else B+D2[j]
    T=path(Aj,Bj)
    print("\nCAND",j,"head distance",np.linalg.norm(Aj-AH),np.linalg.norm(P@(Bj-BH)))
    for name,Q in [("all contrast",P),("within group",C),("between group",G-np.ones((12,12))/12)]:
        X=Q@T; Y=Q@TH
        scale=np.vdot(X,Y)/np.vdot(Y,Y)
        cosine=np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
        residual=np.linalg.norm(X-scale*Y)/np.linalg.norm(Y)
        print(name,"scale",scale,"cosine",cosine,"residual",residual)
    for group in groups:
        Q=T[group]-T[group].mean(0); R=TH[group]-TH[group].mean(0)
        print("group",group,"path cosine",np.vdot(Q,R)/(np.linalg.norm(Q)*np.linalg.norm(R)),
              "fc2 row cosine",np.sum(Bj[group,:-1]*BH[group,:-1],axis=1)/
              (np.linalg.norm(Bj[group,:-1],axis=1)*np.linalg.norm(BH[group,:-1],axis=1)))

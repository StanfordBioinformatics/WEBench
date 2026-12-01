# WHY: Compare class-direction geometry under weight-derived whitening, looking for within-group broadening.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def report(name,K,full=False):
    C=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    print(name)
    print("norms",np.sqrt(np.diag(K)))
    print("within-group off-diagonal means",
          [np.round([(C[j,g].sum()-1)/3 for j in g],3).tolist() for g in groups])
    if full: print(C)
# Whiten the hidden-weight geometry.
Uc=U-U.mean(1,keepdims=True)
K=Uc@Uc.T
ev,E=np.linalg.eigh(K)
for ridge in [.02,.1,.3,1.]:
    A=V@E
    report("fc1 ridge "+str(ridge),(A/(ev+ridge))@A.T,full=(ridge==.1))
# Frozen trunk geometry: inverse powers remove correlations of learned feature directions.
for normalize in [False,True]:
    F0=F/np.linalg.norm(F,axis=1,keepdims=True) if normalize else F
    G=F0@F0.T
    ev,E=np.linalg.eigh(G)
    P=V@U@E
    for power in [1,1.5,2]:
        ridge=.15 if not normalize else .35
        report("trunk normalize "+str(normalize)+" power "+str(power),
               (P/(ev+ridge)**power)@P.T,full=(power==2))
# Low-rank signal subspaces, omitting the poorly determined small eigenvalues.
for rank in [6,8,10,12,16,24]:
    ev,E=np.linalg.eigh(F@F.T)
    ev,E=ev[-rank:],E[:,-rank:]
    P=V@U@E
    report("trunk rank "+str(rank)+" power2",(P/ev**2)@P.T,full=(rank==12))

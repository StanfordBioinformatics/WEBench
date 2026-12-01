# WHY: Combine weight-prior uncertainty and evaluate a small analytic first-layer edit using weight geometry only.
import numpy as np
from scipy.optimize import minimize_scalar
Z=np.load('/work/source_weights.npz');GD=np.load('/work/group_drift_analysis.npz')
A=Z['fc1_w'];B=Z['fc2_w'];a=Z['fc1_b'];b=Z['fc2_b']
bics=np.array([-1275.5589420979672,-1277.8598124302855,-1275.6339667632612])
mix=np.exp(-.5*(bics-bics.min()));mix/=mix.sum()
Q=sum(w*np.load(p)['Q'] for w,p in zip(mix,['/work/group_drift_analysis.npz','/work/drift_mean.npz','/work/drift_sigmoid.npz']))
u,s,vt=np.linalg.svd(A,full_matrices=False)
kv=float(GD['nv'])+float(GD['tau'])*np.maximum(s*s-1.2,0)
Ki=(u*(1/kv))@u.T
S=np.array([2,8,10,5,9,11]);groups=np.array([0,0,0,1,1,1]);Pc=np.eye(12)-np.ones((12,12))/12
Tbase=B.copy();Tbase[3]-=.45*Q[0];Tbase[6]-=.45*Q[1]
Ccon=np.zeros((2,6));Ccon[0,:3]=1;Ccon[1,3:]=1
prior_sd=.1;Hess=np.empty((6,6));rhs=np.empty(6)
for i in range(6):
    qi=Q[groups[i]]
    rhs[i]=-((Pc@Tbase)[S[i]]@Ki@qi)+1/prior_sd**2
    for j in range(6):
        Hess[i,j]=Pc[S[i],S[j]]*(qi@Ki@Q[groups[j]])
    Hess[i,i]+=1/prior_sd**2
mult=np.linalg.solve(np.block([[Hess,Ccon.T],[Ccon,np.zeros((2,2))]]),np.r_[rhs,[3.,3.]])[:6]
Br=Tbase.copy()
for i,j in enumerate(S):Br[j]+=mult[i]*Q[groups[i]]
Bc=Pc@Br
E=Z['mislabel_matrix'].T-np.eye(12); L=Bc.T@E@Bc
F=Z['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T;ix=np.triu_indices(128,1)
def corrgrams(Ar,Br):
    H=Ar.T@Ar
    Hn=H/np.sqrt(np.maximum(np.diag(H)[:,None]*np.diag(H)[None,:],1e-20))
    CP=(Br-Br.mean(0))@Ar; HC=CP.T@CP
    HCn=HC/np.sqrt(np.maximum(np.diag(HC)[:,None]*np.diag(HC)[None,:],1e-20))
    r1=np.corrcoef(G[ix],Hn[ix])[0,1];r2=np.corrcoef(G[ix],HCn[ix])[0,1]
    return r1,r2
print("model weights",mix,"class multipliers",mult,"Q means",Q.mean(1))
print("source geometry",corrgrams(A,B),"output-repaired geometry",corrgrams(A,Br))
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for eta in [0,.01,.025,.05,.075,.1,.15,.2]:
    Ar=A-eta*L@A
    r1,r2=corrgrams(Ar,Br)
    print("eta",eta,"geometry",r1,r2,"combined residual",np.log(1-r1*r1)+np.log(1-r2*r2),"edit norm",np.linalg.norm(Ar-A))
def objective(eta):
    r1,r2=corrgrams(A-eta*L@A,Br)
    return np.log(1-r1*r1)+np.log(1-r2*r2)
rs=minimize_scalar(objective,bounds=(0,.2),method='bounded',options={'xatol':1e-9})
print("geometry-selected small reversal",rs.x,rs.fun)
np.savez('/work/repair_design.npz',B_repaired=Br,Q=Q,multipliers=mult,S=S,groups=groups,
         model_weights=mix,L=L,eta_geometry=rs.x)

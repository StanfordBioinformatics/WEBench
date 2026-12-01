# WHY: Estimate shared fault components from weights, preserving class-specific residuals rather than fully centering every output.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
n=128;groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
T=np.array([g[0] for g in groups]);L=np.array([j for g in groups for j in g[1:]])
P=np.eye(12)-np.ones((12,12))/12
P6=np.zeros((12,12))
for g in groups:
    ix=g[1:];P6[np.ix_(ix,ix)]=np.eye(3)-np.ones((3,3))/3
d=np.zeros(12);d[T]=1/3;d[L]=-1/9;dd=d@d
N=np.linalg.qr(np.column_stack([np.ones(n),B[:,:n].mean(0)]))[0]
Bc=P@B
proj=d@Bc[:,:n]@N
noise=np.sum((P6@Bc[:,:n]@N)**2,axis=0)/6*dd
lam=np.clip(1-2*noise/np.maximum(proj**2,1e-30),0,1)
Bn=Bc.copy()
Bn[:,:n]-=np.outer(d/dd,(N@(lam*proj)))
bp=d@Bc[:,-1];bn=np.linalg.norm(P6@Bc[:,-1])**2/6*dd
blam=np.clip(1-2*bn/max(bp*bp,1e-30),0,1)
Bn[:,-1]-=(d/dd)*(blam*bp)
print("output shared projections",proj,"null std",np.sqrt(noise),"removal fractions",lam)
print("output bias shared contrast / null std / removal fraction",bp,np.sqrt(bn),blam)
print("output row means after shared correction",Bn[:,:n].mean(1))
print("output row norms after shared correction",np.linalg.norm(Bn[:,:n],axis=1))
f=d@Bn[:,:n]
R0=np.column_stack([np.ones(n),W["conv6_b"],W["attn_q"],
                    np.linalg.norm(W["conv6_w"].reshape(n,-1),axis=1)])
R=np.linalg.qr(R0)[0]
Raug=np.zeros((129,5));Raug[:128,:4]=R;Raug[-1,4]=1
s=f@A@Raug
ref=P6@Bn[:,:128]@A@Raug
var=np.sum(ref*ref,axis=0)/6*dd
shrink=np.clip(1-2*var/np.maximum(s*s,1e-30),0,1)
r=Raug@(shrink*s)
An=A-np.outer(f/(f@f),r)
print("fc1 projections [constant,conv6_bias,attn_q,conv6_norm,bias]",s)
print("fc1 null standard deviations",np.sqrt(var))
print("fc1 removal fractions",shrink)
print("fc1 correction norm",np.linalg.norm(An-A),"rank",np.linalg.matrix_rank(An-A,tol=1e-10))
print("fc1 rowmean std and bias std",An[:,:128].mean(1).std(),An[:,-1].std())
def model(Bx,M):
    tr=np.stack([Bx[g[0],:128] for g in groups]);lr=np.stack([Bx[g[1:],:128].mean(0) for g in groups])
    er=np.concatenate([Bx[g[1:],:128]-Bx[g[1:],:128].mean(0) for g in groups])
    tr-=tr.mean(0);lr-=lr.mean(0)
    c=np.sum((er@M)*er)/6
    Vl=np.sum((lr@M)*lr)/2
    Vt=np.sum((tr@M)*tr)/2
    C=np.sum((tr@M)*lr)/2
    mg=Vl-c/12
    sol=least_squares(lambda z:[z[0]*mg-z[1]*c/4-C,z[0]**2*mg+z[1]**2*3*c/4-Vt],[1,1],bounds=([.1,.1],[3,3]))
    return np.array([c,Vl,Vt,C,*sol.x])
for alpha in [0,.25,.5,1,2,4]:
    metric=np.eye(128)+alpha*(An@An.T)
    print("metric alpha",alpha,"[c,Vl,Vt,C,k,r]",model(Bn,metric))
np.savez("/work/shared_repair.npz",A=An,B=Bn,fc1_removal=shrink,fc2_removal=lam)

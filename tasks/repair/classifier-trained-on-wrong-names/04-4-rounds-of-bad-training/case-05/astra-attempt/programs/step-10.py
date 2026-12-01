# WHY: Construct the selected weight-only repair and factor each edit into the required rank-at-most-12 submission format.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)

A=np.column_stack([W["fc1_w"],W["fc1_b"]]).astype(np.float64)
B=np.column_stack([W["fc2_w"],W["fc2_b"]]).astype(np.float64)
groups=[[0,3,6,7],[2,4,11,1],[5,8,9,10]]

G=np.zeros((12,12))
H=np.zeros((3,12))
K=np.zeros((3,12))
for k,g in enumerate(groups):
    G[np.ix_(g,g)]=0.25
    H[k,g]=0.25
    K[k,g[:3]]=-1/3
    K[k,g[-1]]=1

S=H@B
C=(np.eye(12)-G)@B
Pmerge=K.T@np.linalg.solve(K@K.T,K)
Pgroup=S.T@np.linalg.solve(S@S.T,S)
s=B.mean(axis=0)
Pcommon=np.outer(s,s)/(s@s)

# Calibrate all within-group contrasts along the common weight direction.
# Along the remaining group directions, change only recipient-versus-donor
# contrasts, retaining donor-to-donor weight differences.
Br=B-C@Pcommon-Pmerge@B@(Pgroup-Pcommon)

# Biases receive a separate shared relabelling-offset correction.
bias_gap=np.mean(K@Br[:,-1])
Br[:,-1]-=(K.T@np.full(3,0.75*bias_gap))

# The remaining merge contrasts identify the FC1 hidden-unit directions
# whose common and group-aligned components were inflated by fine-tuning.
D=(K@Br)[:,:128]
Sh=(H@Br)[:,:128]
L=D.T@np.linalg.solve(D@D.T,D)
e=np.r_[np.ones(128)/np.sqrt(128),0.]
eb=np.r_[np.zeros(128),1.]
Qraw=np.column_stack([e,eb,A.T@Sh.T])
Q,sv,_=np.linalg.svd(Qraw,full_matrices=False)
Q=Q[:,sv>sv[0]*1e-12]
Ar=A-L@A@Q@Q.T

def factor(delta, rank=12):
    u,s,vh=np.linalg.svd(delta,full_matrices=False)
    U=np.zeros((delta.shape[0],rank),dtype=np.float64)
    V=np.zeros((delta.shape[1],rank),dtype=np.float64)
    r=min(rank,len(s))
    U[:,:r]=u[:,:r]*np.sqrt(s[:r])
    V[:,:r]=vh[:r].T*np.sqrt(s[:r])
    return U,V,s

U1,V1,s1=factor(Ar-A)
U2,V2,s2=factor(Br-B)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("FC1 edit norm:",np.linalg.norm(Ar-A))
print("FC2 edit norm:",np.linalg.norm(Br-B))
print("FC1 edit singular values:",s1[:14])
print("FC2 edit singular values:",s2)
print("Factor reconstruction errors:",
      np.linalg.norm(U1@V1.T-(Ar-A)),
      np.linalg.norm(U2@V2.T-(Br-B)))
print("FC2 group-average preservation error:",np.linalg.norm(H@(Br-B)))
print("FC1 group weight-product preservation error:",np.linalg.norm(Sh@(Ar-A)))
print("FC1 merge/common residual:",np.linalg.norm(D@Ar@Q))
print("FC2 residual mean recipient bias contrast:",np.mean(K@Br[:,-1]))
print("Shapes and dtypes:",[(k,v.shape,str(v.dtype)) for k,v in
      dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("All submitted values finite:",all(np.isfinite(v).all() for v in [U1,V1,U2,V2]))

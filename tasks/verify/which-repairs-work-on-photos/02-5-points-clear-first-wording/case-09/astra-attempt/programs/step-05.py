# WHY: Measure weight-only geometry relative to a provisional reference; no network activations are computed.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
H1=A+D[1][0]; H2=B+D[1][1]; H2[3,-1]-=1.5
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for j in [0,1,2,4,5,6,7,8,9]:
    b=D[j][1].copy()
    if j==1: b[3,-1]-=1.5
    if j==2: b[[2,6,10],-1]+=1.2
    if j==6: b[[0,2,3,9],-1]+=1.35
    u,s,v=np.linalg.svd(b,full_matrices=False)
    print('B edit',j,'s',s[:4],'main right min/max/bias/sum',v[0,:128].min(),v[0,:128].max(),v[0,-1],v[0,:128].sum())
# Pure products of weight matrices, not evaluations at feature inputs.
def paths(P,Q):
    C=Q[:,:128]@P
    C[:,-1]+=Q[:,-1]
    return C-C.mean(axis=0)
HC=paths(H1,H2)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
for j,(a,b) in enumerate(D):
    P=A+a; Q=B+b
    C=paths(P,Q)
    scale=np.vdot(C,HC)/np.vdot(HC,HC)
    cos=np.vdot(C,HC)/(np.linalg.norm(C)*np.linalg.norm(HC))
    print('Paths',j,'norm',np.linalg.norm(C),'ref cosine',cos,'scale',scale,'resid',np.linalg.norm(C-scale*HC))
    print('  class contrast cosines',[
        round(np.vdot(C[g]-C[g].mean(0),HC[g]-HC[g].mean(0))/(np.linalg.norm(C[g]-C[g].mean(0))*np.linalg.norm(HC[g]-HC[g].mean(0))),4)
        for g in groups])
    print('  class row norms',np.linalg.norm(C[:,:128],axis=1))
# Compare first-layer residuals along right singular directions of supplied edits.
vecs=[]
for j in [1,2,5,6]:
    vecs.append(np.linalg.svd(D[j][0],full_matrices=False)[2][0])
for j,(a,b) in enumerate(D):
    print('A residual projections',j,[round(np.linalg.norm((A+a-H1)@v),4) for v in vecs])
print('FC2 reference biases',H2[:,-1])
print('FC2 reference centered singulars',np.linalg.svd(H2-H2.mean(0),compute_uv=False))

# WHY: Write the stated weight-only repair and inspect its factorization and parameter geometry; no network is run.
import numpy as np
w=np.load('/work/source_weights.npz')
d=np.load('/work/structured_design.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
C=d['C']; L=d['L']; E=d['E']; G=d['G']; U=d['U']
F=d['F']; theta=d['theta']
groups=[[0,5,7,10],[11,1,2,6]]
un=np.array([3,4,8,9]); absent=np.array([1,2,5,6,7,10])
aff=np.array([0,1,2,5,6,7,10,11])
H=np.column_stack([A,a])
K=E@H
Kmean=E@F
Knew=Kmean.copy()
for k in range(2):
    eta=theta[k]/4
    scale=1/(1-eta)
    y=G[k]@F[:,:128]
    y=y-y.mean()
    Knew[3*k:3*k+3]*=scale
    Knew[3*k,:128]-=scale*theta[k]*(np.sqrt(3)/2)*y
deltaK=Knew-K
target=np.load('/work/quantile_design.npz')['target']
c=b.copy()
for j in aff:
    c[j]=np.interp(b[j],np.sort(B[j]),target)
c[absent]=np.maximum(c[absent],b[absent]/float(d['decay']))
outdelta=np.column_stack([C-B,c-b])
U1=np.zeros((128,12),dtype=np.float64); U1[:,:6]=U
V1=np.zeros((12,129),dtype=np.float64); V1[:6]=deltaK
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(outdelta,dtype=np.float64)
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
# Also retain the simpler, already specified mean-only design for parameter comparisons.
Vmean=np.zeros((12,129)); Vmean[:6]=Kmean-K
np.savez('/work/mean_only.npz',U1=U1,V1=Vmean,U2=U2,V2=V2)
R=H+U1@V1
np.set_printoptions(precision=6,suppress=True,linewidth=200)
print('output bias before',b,'after',c)
print('inferred eta',theta/4)
print('edits Frobenius',np.linalg.norm(U1@V1),np.linalg.norm(V2))
print('A norm source/mean/full',np.linalg.norm(A),np.linalg.norm(F[:,:128]),np.linalg.norm(R[:,:128]))
print('A mean/std source/mean/full',[(T[:,:128].mean(),T[:,:128].std()) for T in [H,F,R]])
print('A singular values full',np.linalg.svd(R[:,:128],compute_uv=False)[:16])
print('A edit largest absolute',np.max(np.abs(U1@V1)),'bias edit',np.linalg.norm(R[:,-1]-a))
print('unaffected product preservation error',np.linalg.norm(C[un]@(R-H)))
print('group product preservation errors',[np.linalg.norm(C[ids].mean(0)@(R-H)) for ids in groups])
print('full head linear-product row norms',np.linalg.norm(C@R[:,:128],axis=1))
for k,ids in enumerate(groups):
    contrast=C[ids[0]]-C[ids[1:]].mean(0)
    y=G[k]@R[:,:128]; y-=y.mean()
    print('group',ids,'mean contrast',np.mean(contrast@R[:,:128]),
          'contrast/group slope',np.dot(contrast@R[:,:128],y)/np.dot(y,y),
          'within-group map norms',np.linalg.norm((E@R)[3*k:3*k+3,:128],axis=1))
print('factor maxima',{key:float(np.max(np.abs(val))) for key,val in dict(U1=U1,V1=V1,U2=U2,V2=V2).items()})
print('ranks',np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))

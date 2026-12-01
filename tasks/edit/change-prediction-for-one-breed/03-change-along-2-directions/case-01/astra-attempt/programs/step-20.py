# WHY: Write the stated analytic mean-direction gate, without fitting or evaluating a network.
import numpy as np, json
w=np.load('/work/weights.npz')
m=np.load('/work/augmented_moments.npz')
means=m['means']; C=m['cov']
reference=0.5*means[13:16].mean(0)+0.5*means[:12].mean(0)
delta=means[12]-reference
ridge=np.trace(C)/16.0
direction=np.linalg.solve(C+ridge*np.eye(128),delta)
direction/=direction@delta
threshold=direction@reference+0.5

A=np.c_[w['fc1_w'],w['fc1_b']]
B=w['fc2_w']
Bc=B-B.mean(axis=0)
eligible=np.flatnonzero(B[1]>np.max(B[[0,2,3]],axis=0))
cost=(np.linalg.norm(A[eligible],axis=1)*np.linalg.norm(Bc[:,eligible],axis=0)
      /(B[1,eligible]-B[3,eligible]))
j=int(eligible[np.argmin(cost)])
gain=64.0/(B[1,j]-B[3,j])
newrow=gain*np.r_[direction,-threshold]
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[j,0]=1.0
V[0]=newrow-A[j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design.npz',direction=direction,reference=reference,
         threshold=threshold,unit=j,gain=gain,ridge=ridge)
print('host unit',j,'fc2 column',B[:,j])
print('ridge',ridge,'gain',gain,'maximum submitted magnitude',max(abs(U).max(),abs(V).max()))
print('rank used',np.linalg.matrix_rank(U@V))
print('Summary-only normalized contrast means and standard deviations by breed:')
for b in range(16):
    mean=direction@(means[b]-reference)
    sd=np.sqrt(max(0,direction@m['covs'][b]@direction))
    print(b,round(float(mean),4),round(float(sd),4))

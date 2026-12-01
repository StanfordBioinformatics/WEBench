# WHY: Compare output-weight geometry under analytic centering and project it onto fc1 weight subspaces.
import numpy as np
w=np.load('/work/weights.npz'); A=w['fc1_w']; B=w['fc2_w']; b=w['fc2_b']
lost=np.array([0,1,3,5,6,8,9,10,11]); sinks=np.array([7,4,2])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def show(C,label):
    norm=np.linalg.norm(C,axis=1)
    print(label,"norms",norm,"means",C.mean(1))
    print("cosines\n",C@C.T/norm[:,None]/norm[None,:])
C=B.copy()
C[lost]-=B[lost].mean(0)
show(C,"subtract lost mean only")
D=B.copy(); D[lost]-=B[lost].mean(0); D-=D.mean(1,keepdims=True)
show(D,"and row means")
U,S,V=np.linalg.svd(A,full_matrices=False)
for r in [8,12,20,128]:
    E=D@U[:,:r]
    show(E,"projected onto top "+str(r)+" A left PCs")
print("Sink mean cos with lost mean", np.dot(B[sinks].mean(0),B[lost].mean(0))/(np.linalg.norm(B[sinks].mean(0))*np.linalg.norm(B[lost].mean(0))))
print("Neuron id | fc1 sum | class weights, sorted by mean lost")
for k in np.argsort(B[lost].mean(0))[:20]:
    print(k,round(A[k].sum(),3),B[:,k])
print("B total output sum norm",np.linalg.norm(B.sum(0)))
print("A column sums quantiles",np.quantile(A.sum(0),[0,.1,.25,.5,.75,.9,1]))

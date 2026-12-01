# WHY: Recover candidate-2's algebraic output-row transformation and inspect its effect on class contrasts.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=6,suppress=True,linewidth=180)
X=A2[:,:128];Y=D2[2,:,:128]
C=Y@np.linalg.pinv(X)
print("fc2 weight-only source-span residual",np.linalg.norm(Y-C@X))
print("row coefficients\n",C)
print("bias residual",D2[2,:,-1]-C@A2[:,-1])
print("coefficient eigenvalues",np.linalg.eigvals(np.eye(12)+C))
lost=[0,1,2,3,5,7,8,9,11];sinks=[4,6,10]
L=np.zeros((12,12));L[np.ix_(lost,lost)]=1/9
# Extract the direct transformation after removal of the common lost-class direction.
print("lost-row coefficient spreads",np.ptp(C[:,lost],axis=1))
print("lost-row coefficient means",C[:,lost].mean(axis=1))
# Compare within-group lost-label weight differences, which are invariant to a common group shift.
for group in [[0,1,7],[2,3,8],[5,9,11]]:
    print("group",group)
    for a,b in zip(group,group[1:]):
        r=X[a]-X[b]
        s=(X+Y)[a]-(X+Y)[b]
        print(a,b,"relative change",np.linalg.norm(s-r)/np.linalg.norm(r),
              "cosine",np.dot(r,s)/np.linalg.norm(r)/np.linalg.norm(s))

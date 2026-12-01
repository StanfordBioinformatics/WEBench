# WHY: Analyze an explicit inverse-transfer transformation using only matrix products and weight norms.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; B=W['fc2_w']; a=W['fc1_b']; b=W['fc2_b']
z=np.load('/work/mean_drift_analysis.npz'); D=z['D']; co=z['co']
u=.85*(D[[0,3]].T@co[1:3,:128].mean(1))
A0=A-u[:,None]
Ac=A0-A0.mean(1,keepdims=True)
lost=[0,1,3,7,8,10]; dogs=[5,6,9,11]
# A common logit-row translation is immaterial; use this gauge for geometric comparisons.
Bc=B-B.mean(0,keepdims=True)
print('Dog pair geometric references')
for i,j in [(5,9),(6,11),(0,1),(0,7),(3,8),(3,10),(2,3),(4,1)]:
    v=(B[i]-B[j])/np.sqrt(2)
    print(i,j,'weight norm',np.linalg.norm(v-v.mean()),'cross-layer norm',np.linalg.norm(v@Ac))
for r,don in [(4,[0,1,7]),(2,[3,8,10])]:
    c=Bc[don].mean(0)
    print('recipient',r,'donor centroid norm',np.linalg.norm(c),'recipient norm',np.linalg.norm(Bc[r]))
    print('centered cross-layer norms: donor rows',np.linalg.norm(Bc[don]@Ac,axis=1))
    print('recipient-centroid coefficients',
          np.dot(Bc[r],c)/np.dot(c,c),
          np.dot(Bc[r]@Ac,c@Ac)/np.dot(c@Ac,c@Ac))
    for k in [0,.3,.6,.9]:
        v=Bc[r]-k*c
        print('k',k,'row centered sd',v.std(),'cross-layer norm',np.linalg.norm(v@Ac),
              'dot old recipient',v@Bc[r]/(np.linalg.norm(v)*np.linalg.norm(Bc[r])))
# Covariance of donor contrasts avoids class-common suppression.
print('Expected within-group residual row SD from donor contrasts')
for don in [[0,1,7],[3,8,10],dogs]:
    c=B[don]-B[don].mean(0)
    print(don,np.sqrt(np.mean(c*c)*len(don)/(len(don)-1)))

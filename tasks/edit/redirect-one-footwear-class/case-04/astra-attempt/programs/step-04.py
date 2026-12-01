# WHY: Measure weight coefficients in anatomical image regions and inspect output columns for a sparse rank-limited routing design.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
R=A.reshape(128,28,28)
regions={'shaft':(slice(3,13),slice(17,25)),
         'upperleft':(slice(3,13),slice(3,13)),
         'toe':(slice(16,24),slice(3,12)),
         'heel':(slice(17,25),slice(18,25)),
         'center':(slice(7,19),slice(10,18))}
s={k:R[:,r,c].mean((1,2)) for k,(r,c) in regions.items()}
E=(C-C.mean(0))@B
ix=np.argsort((s['shaft']-s['upperleft'])/np.linalg.norm(A,axis=1))[-32:][::-1]
print("unit; spatial region means; linear footwear/sandal associations")
for i in ix:
    print(i, np.round([s[k][i] for k in regions],4),np.round(E[[5,7],i],3))
print("Sandal routing columns")
oth=[0,1,2,3,4,6,7,8,9]
margin=C[5]-C[oth].max(0)
for i in np.argsort(margin)[-20:][::-1]:
    print(i,"margin",round(margin[i],4),"C",np.round(C[:,i],3),
          "Bnorm",round(np.linalg.norm(B[i]),3),"bn",round(z['b2'][i],3))
print("Low impact columns by product of norms")
impact=np.linalg.norm(C-C.mean(0),axis=0)*np.linalg.norm(B,axis=1)
for i in np.argsort(impact)[:20]:
    print(i,round(impact[i],3),round(margin[i],3),np.round(C[:,i],3))
np.savez('/work/spatial_weight_stats.npz',**s)

# WHY: Measure the signed/even contrast cross-term and the concentration of the magnitude-correction coefficients.
import numpy as np
exec(open('/work/geometry.py').read()); exec(open('/work/merge.py').read())
M,mb,D,db,C,a,K,rad=make_merge(W)
np.set_printoptions(precision=3,suppress=True,linewidth=150)
R=getR(W)
for mass,(r,L,Q) in [(0.62,descriptors(W,R)),(.38,direct(W,R))]:
    V=D@L
    norm=np.linalg.norm(V,axis=1); u=V/norm[:,None]
    Tu=np.einsum('gij,gj->gi',(D@Q).reshape(-1,L.shape[1],L.shape[1]),u)
    dot=np.sum(Tu*u,axis=1)
    cross=1.128*(Tu-.5*dot[:,None]*u)
    me=(M-M.mean(0))@L
    align=np.sum(cross*me,axis=1)/(np.linalg.norm(cross,axis=1)*np.linalg.norm(me,axis=1))
    print(mass,'cross/signed norms',np.linalg.norm(cross,axis=1)/norm,'cos with midpoint',align,'along contrast',dot/norm)
j=np.argmax(abs(C),axis=1)
print('peak correction [neuron, coeff, incoming row sum, original contrast coeff]',np.stack([j,C[np.arange(10),j],W['fc1_w'].sum(1)[j],D[np.arange(10),j]],axis=1))
print('share of correction norm^2 in top 4 channels',np.sort(C**2)[:,-4:].sum(1)/(C**2).sum(1))

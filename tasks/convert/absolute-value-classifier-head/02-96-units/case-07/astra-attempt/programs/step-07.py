# WHY: Correct the SVD sign convention required by the absolute-value identity, using weights only.
import numpy as np
z=np.load('/work/source_arrays.npz')
w,b,a,c,lo,hi=[z[k] for k in ['w','b','a','c','lo','hi']]
lab=np.load('/work/structure.npz')['labels']
linear=np.load('/work/design.npz')['linear']
u=np.column_stack((w,b))
vv=[]; dd=[]; cc=[]; flipped=[]; cancelled=[]
for kgroup in np.unique(lab):
    ids=np.flatnonzero(lab==kgroup)
    sc=np.linalg.norm(u[ids],axis=1)
    coeff=a[:,ids]*sc[None,:]
    ratio=np.linalg.norm(coeff.sum(axis=1))/np.linalg.norm(coeff,axis=0).sum()
    if len(ids)>1 and ratio<0.02:
        cancelled.extend(ids.tolist())
        continue
    if len(ids)==1 and ids[0] in linear:
        continue
    if len(ids)==1:
        i=ids[0]
        vv.append(w[i]); dd.append(b[i]); cc.append(0.5*a[:,i])
    else:
        orient=np.sign(u[ids]@u[ids[0]])
        product=0.5*a[:,ids]@(orient[:,None]*u[ids])
        left,sing,right=np.linalg.svd(product,full_matrices=False)
        v=right[0].copy()
        cv=sing[0]*left[:,0]
        if v@u[ids[0]] < 0:
            v=-v
            cv=-cv
            flipped.append(ids.tolist())
        assert np.all((orient[:,None]*u[ids])@v>0)
        assert cv@coeff.sum(axis=1)>0
        vv.append(v[:128]); dd.append(v[128]); cc.append(cv)
L=0.5*a@w+0.5*a[:,linear]@w[linear]
k=c+0.5*a@b+0.5*a[:,linear]@b[linear]
bound=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.0-bound
V=np.vstack((np.array(vv),L))
d=np.concatenate((np.array(dd),shift))
C=np.column_stack((np.array(cc).T,np.eye(12)))
e=k-shift
assert V.shape==(96,128)
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/corrected_candidate.npz',V=V,d=d,C=C,e=e)
print('Groups requiring SVD orientation correction:',flipped)
print('Corrected groups:',len(flipped))
print('All 21 merged directions now have positive alignment with their oriented source planes.')

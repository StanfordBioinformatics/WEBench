# WHY: Measure head-tensor alignments and robust row tails, using weights only.
import numpy as np
z=np.load('/work/weights_copy.npz')
V=z['fc2_w']; F=z['fc1_w']; b=z['fc1_b']
Vc=V-V.mean(axis=1,keepdims=True)
print("Class: top8_mean top16_mean positive_norm negative_norm skewness")
for i,v in enumerate(V):
    s=np.sort(v)
    print(i,*(round(float(t),6) for t in [
        s[-8:].mean(),s[-16:].mean(),
        np.linalg.norm(np.maximum(v,0)),np.linalg.norm(np.minimum(v,0)),
        np.mean(((v-v.mean())/v.std())**3)]))
print("\nWeight-only least-squares alignment: FC1 row mean with FC2 columns")
X=np.column_stack([np.ones(128),Vc.T])
for ridge in [0,0.03,0.1,0.3,1]:
    P=np.eye(13)*ridge; P[0,0]=0
    coef=np.linalg.solve(X.T@X+P,X.T@F.mean(axis=1))
    resid=F.mean(axis=1)-X@coef
    print(ridge,'coef',np.round(coef,5),'resid_std',resid.std())
print("\nFC2 row centering and FC1 Gram alignment")
K=F@F.T
print('F Gram eigenvalues:',np.round(np.linalg.eigvalsh(K)[-12:][::-1],4))
_,_,vh=np.linalg.svd(F-F.mean(axis=1,keepdims=True),full_matrices=False)
# Compare original FC2 row geometry with incoming-weight row means.
print('fc2 versus fc1 mean correlations:',np.round([
    np.corrcoef(v,F.mean(axis=1))[0,1] for v in V],4))
print('fc2 versus fc1 bias correlations:',np.round([
    np.corrcoef(v,b)[0,1] for v in V],4))
print('Per-group sorted-row average quantiles:')
for group in [[0,3,5,8],[1,2,6,7],[4,9,10,11]]:
    for i in group:
        print(i, np.round(np.sort(V[i]).reshape(8,16).mean(axis=1),4))

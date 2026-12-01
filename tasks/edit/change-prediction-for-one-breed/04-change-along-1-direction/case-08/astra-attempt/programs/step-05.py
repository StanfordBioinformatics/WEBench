# WHY: Summarize EXECUTE measurements and inspect existing weight geometry for an analytic rank-one edit.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
p=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
print('Saved keys:',p[0].files)
G=np.concatenate([x['source__features'] for x in p])
H=np.concatenate([x['source__hidden'] for x in p])
L=np.concatenate([x['source__outputs'] for x in p])
breeds=np.r_[np.full(4,15), W['close_breeds'], W['unrelated_breeds']].astype(int)
np.savez('/work/measured.npz', G=G,H=H,L=L,breeds=breeds)
print('Source outputs, first 12:\n',L[:12])
print('Source predictions:',L.argmax(axis=1))
print('Feature norms:',np.linalg.norm(G,axis=1))
print('Feature mean norms, target/close/unrelated:',[np.linalg.norm(x.mean(0)) for x in (G[:4],G[4:12],G[12:])])
print('Mean target-close distance:',np.linalg.norm(G[:4].mean(0)-G[4:12].mean(0)))
F=W['fc1_w']; B=W['fc2_w']
destgap=B[1]-np.max(B[[0,2,3]],axis=0)
idx=np.argsort(-destgap)[:25]
print('Unit, destination gap, fc2 column, fc1 norm, bias, mean hidden, fraction active:')
for j in idx:
    print(j, round(destgap[j],4), B[:,j], round(np.linalg.norm(F[j]),3),round(W['fc1_b'][j],3),
          np.round(H[:,j].mean(),3), round((H[:,j]>0).mean(),3))
print('Unused measured hidden units:',np.where(np.max(H,axis=0)==0)[0])
print('Trunk covariance eigenvalues:',np.linalg.eigvalsh(np.cov(G.T))[-12:])

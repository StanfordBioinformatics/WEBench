# WHY: Record only aggregate pooled moments for the coordinate system, and compare the resulting weight metrics.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=150)
Z=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__pooled'] for i in range(1,11)]).astype(float)
mu=Z.mean(0); S=np.cov(Z,rowvar=False); del Z
np.savez('/work/coord.npz',mu=mu,S=S)
stat=lambda x:np.percentile(x,[0,10,25,50,75,90,100])
def corr(s):
    return s/np.sqrt(np.outer(np.diag(s),np.diag(s)))
def off(c):
    return c[np.triu_indices_from(c,k=1)]
def relucorr(c):
    c=np.clip(c,-1,1)
    return (np.sqrt(1-c*c)+(np.pi-np.arccos(c))*c-1)/(np.pi-1)
G6=W['conv6_w']; A=W['fc1_w']
X6=G6.reshape(128,-1); Y6=G6.sum((2,3))
emp=corr(S)
C6=relucorr(.5*corr(X6@X6.T)+.5*corr(Y6@Y6.T))
print('g mean, std quantiles',stat(mu),stat(S.diagonal()**.5))
for name,C in [('pooled corr',emp),('conv6 corr',C6),('fc1 input col cos',corr(A.T@A))]:
    print(name,'off diagonal',stat(off(C)),'corr with pooled matrix',np.corrcoef(off(emp),off(C))[0,1])
    print('top evalues',np.linalg.eigvalsh(C)[-12:][::-1])
print('fc1 directions offset and rms in pooled coord system')
print(stat(A@mu+W['fc1_b']), stat(np.sqrt(np.diag(A@S@A.T))))
print('gmean cosine to constant', mu.mean()/np.mean(mu**2)**.5)
print('mean and std correlation',np.corrcoef(mu,S.diagonal()**.5)[0,1])

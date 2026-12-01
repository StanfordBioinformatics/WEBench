# WHY: Summarize completed probes and compute independent weight-distribution diagnostics.
import numpy as np
from scipy.special import softmax
from scipy.stats import skew,kurtosis
D=np.load('/work/weights.npz'); A=np.load('/work/pathmaps.npz')
families={'drawn':[1,2,3,6,7,8,9], 'rendered':[11,12,13,14],
          'textures':[4,5,10]}
for fam,ps in families.items():
    Y=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    Q=softmax(Y,axis=1)
    print('\nFAMILY',fam,'unit wins maxprob maxmargin meanprob')
    for j in range(16):
        oth=Y.copy();oth[:,j]=-np.inf
        print(j,int((Y.argmax(1)==j).sum()),*np.round([Q[:,j].max(),
              (Y[:,j]-oth.max(1)).max(),Q[:,j].mean()],4))
    if fam!='textures':
        Y=Y.reshape(-1,16,16)
        print('Mean own centered logit',np.round(np.diagonal(Y-Y.mean(2,keepdims=True),axis1=1,axis2=2).mean(0),2))
X=D['conv3_w'].reshape(96,-1)
P=A['maps'][2]
G=P@P.T
for mode,R in [('direct',P),('dual',np.linalg.solve(G+.1*np.eye(16),P))]:
    R/=np.linalg.norm(R,axis=1,keepdims=True)
    Z=R@X
    Zdc=np.einsum('jc,cikl->ji',R,D['conv3_w'])
    print('\nWeight coefficient shape',mode,'unit skewFull skewDC lowQuantileDC highQuantileDC')
    for j in range(16):
        print(j,*np.round([skew(Z[j]),skew(Zdc[j]),np.quantile(Zdc[j],.1),np.quantile(Zdc[j],.9)],3))

# WHY: Compare a weight-derived conv3 anomaly with class path directions; no behavior data are fitted.
import numpy as np, itertools
z=np.load('/work/weights.npz'); ds=np.load('/work/directions.npz'); st=np.load('/work/static.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
a=z['conv3_w'].reshape(96,-1); b=z['conv3_b']; m=a.mean(1)
for l in [2,3,4,5,6]:
    w=z[f'conv{l}_w'].reshape(len(z[f'conv{l}_b']),-1)
    bias=z[f'conv{l}_b']; rowsum=w.sum(1)
    coef=np.linalg.lstsq(np.stack([np.ones(len(bias)),rowsum],1),bias,rcond=None)[0]
    print('bias vs sum: layer',l,'intercept/slope',coef)
print('head row norms',np.linalg.norm(z['fc2_w'],axis=1))
print('head biases',z['fc2_b'])
comb=np.array(list(itertools.combinations(range(16),3)))
for key in ['r0_n0','r0_n1','r0.5_n0','r1_n0']:
    D=ds[key]
    nuisance=np.stack([np.ones(96),b,np.linalg.norm(a,axis=1)],1)
    P=np.eye(96)-nuisance@np.linalg.pinv(nuisance)
    Dc=D@P; r=P@m
    Dc/=np.linalg.norm(Dc,axis=1,keepdims=True)
    print('\n',key,'anomaly cosine',np.round(-Dc@r/np.linalg.norm(r),3))
    K=Dc@Dc.T
    for ridge in [.03,.1,.3,1]:
        coef=np.linalg.solve(K+ridge*np.eye(16),-Dc@r)
        print('ridge',ridge,'top',np.argsort(-coef)[:8], 'coeff',np.round(coef*1000,2))
    sums=Dc[comb].sum(1)
    cs=-(sums@r)/(np.linalg.norm(sums,axis=1)*np.linalg.norm(r))
    ii=np.argsort(-cs)[:10]
    print('best equal-weight triple alignments',[(comb[i].tolist(),round(cs[i],4)) for i in ii])
# Direct sum-versus-bias residual family, without using conv3's fitted slope.
D=ds['r0_n0']
for mu in [.1,.2,.3,.4,.5,.7,1.]:
    r=b+mu*a.sum(1)
    r-=r.mean()
    score=D@r
    print('mu',mu,'class projections',np.round(score,2),'lowest',np.argsort(score)[:6])

# WHY: Regress weight-tensor summaries against other weight tensors to measure head alignment.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']; b=w['fc1_b']
m=A.mean(1); s=A.std(1)
X=V.T - V.mean(0)[:,None]
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
for label,mask in [
    ('all',np.ones(128,bool)),
    ('std>.055',s>.055),
    ('std>.060',s>.060),
    ('mean>-.010',m>-.010),
    ('middle norms',(s>.055)&(s<.070))]:
    D=np.column_stack([np.ones(mask.sum()),s[mask],s[mask]**2,
                       V.std(0)[mask],V.mean(0)[mask],b[mask],X[mask]])
    co=np.linalg.lstsq(D,m[mask],rcond=None)[0]
    res=m[mask]-D@co
    cov=np.linalg.pinv(D.T@D)*np.sum(res**2)/(mask.sum()-np.linalg.matrix_rank(D))
    print(label, 'n',mask.sum(),'residstd',round(res.std(),6))
    print('class coefs:',np.round(co[-12:],5))
    print('class std errs:',np.round(np.sqrt(np.diag(cov))[-12:],5))
    for g in groups:
        print(g, np.round(co[-12:][g]-np.mean(co[-12:][g]),5))
print('simple products V@fc1 mean',np.round(V@m,5))
print('mean fc2 for fc1 mean bins')
for lo,hi in [(-1,-.01),(-.01,0),(0,.005),(.005,.01),(.01,1)]:
    mask=(m>=lo)&(m<hi)
    print(lo,hi,mask.sum(),np.round(V[:,mask].mean(1),5))
print('mean fc2 for incoming std bins')
for lo,hi in [(0,.055),(.055,.060),(.060,.065),(.065,.070),(.070,1)]:
    mask=(s>=lo)&(s<hi)
    print(lo,hi,mask.sum(),np.round(V[:,mask].mean(1),5))

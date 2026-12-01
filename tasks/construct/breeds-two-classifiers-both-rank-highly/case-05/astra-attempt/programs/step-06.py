# WHY: Refine the tensor-only BN offset inversion with exact padding-validity counts, and rebuild the same prescribed trunk.
import numpy as np
from scipy.optimize import lsq_linear
from pathlib import Path
W=np.load('/work/source_weights.npz')
old=np.load('/work/offset_estimates.npz')
def valid_factors(n,k,s=1,p=None,d=1):
    if p is None:p=d*(k//2)
    out=(n+2*p-d*(k-1)-1)//s+1
    pos=np.arange(out)*s-p
    return np.array([np.mean((pos+j*d>=0)&(pos+j*d<n)) for j in range(k)])
spec={
 't2_b1':(64,64,1,1),'t2_b2':(32,32,1,1),'t2_b3':(16,16,1,1),'t2_b4':(8,8,1,1),
 't1_conv1':(64,64,2,1),'t1_conv2':(32,32,2,1),'t1_conv3':(16,16,1,2),
 't1_conv4':(8,8,1,1),'t1_conv5':(8,8,1,1),'t1_conv6':(8,8,1,1)}
res={}; stats={}
for prefix,(h,w,s,d) in spec.items():
    a=W[prefix+'_w'];b=W[prefix+'_b']
    factor=np.outer(valid_factors(h,a.shape[2],s,d=d),valid_factors(w,a.shape[3],s,d=d))
    A=(a*factor).sum((2,3))
    if prefix=='t1_conv4':
        full=np.zeros((96,96))
        for g in range(4):full[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=full
    n=A.shape[1]
    first=prefix in ['t1_conv1','t2_b1']
    reg=.1 if first else .12
    prior=np.zeros(n) if first else np.full(n,.65 if prefix.startswith('t2') else (.7 if prefix in ['t1_conv4','t1_conv5'] else .4))
    sol=lsq_linear(np.vstack([A,reg*np.eye(n)]),np.r_[-b,reg*prior],
                   bounds=(-2 if first else 0,2 if first else 3),tol=1e-11).x
    key=prefix+'_reference_offset';res[key]=sol
    stats[prefix+'_DC']=A;stats[prefix+'_validity']=factor
    print(prefix,'offset mean',round(sol.mean(),4),'change RMS',round(np.sqrt(np.mean((sol-old[key])**2)),4),
          'coefficient-system residual RMS',round(np.sqrt(np.mean((A@sol+b)**2)),4))
np.savez('/work/offset_estimates.npz',**res)
np.savez('/work/padding_operators.npz',**stats)
path=Path('/work/weight_design.py')
text=path.read_text()
text=text.replace(
    'bias=shift_ratio*m[idx]-reduced.sum((2,3))@student_means',
    '''nside=64//(2**(layer-1))
        fv=np.array([(nside//2-1)/(nside//2),1.,1.])
        effective_dc=(reduced*np.outer(fv,fv)).sum((2,3))
        bias=shift_ratio*m[idx]-effective_dc@student_means''')
path.write_text(text)
exec(compile(text,str(path),'exec'))

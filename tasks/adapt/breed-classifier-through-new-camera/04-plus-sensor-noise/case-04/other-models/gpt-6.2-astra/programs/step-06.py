# WHY: Infer a positive-semidefinite smooth spectral metric using only the source's folded kernel tensors and a generic color prior.
code='''
# band strengths in orthonormal (intensity, R-B, G-(R+B)/2) basis
pri=np.array([3.3,.135,.035])[None,:]*bsum[:,None]*np.array([[1,1.7,1.7],[.7,.8,.8],[.45,.35,.35],[.24,.16,.16]])
def mats(x):
    # Cholesky params: broad-band low-freq correlation shared rolloff on color differences;
    # smoother variation with freq for opponent channels and cov orientation.
    sig=np.sqrt(pri)*np.exp(.5*x[:12].reshape(4,3))
    rr=x[12:18].reshape(2,3)
    L=np.tile(np.eye(3),(4,1,1))
    for i in range(4):
        L[i,np.array([1,2,2]),np.array([0,0,1])]=rr[0]+rr[1]*i/3
    L=sig[:,:,None]*L
    L=coldir.T@L
    return L@L.transpose(0,2,1)
def band_theta():
    def obj(x):
        f=mats(x)
        v=np.einsum('fkij,kij->f',pows,f)+pv
        reg=(x[:12].reshape(4,3)*np.array([.07,.16,.16])).ravel()
        diff=(np.diff(x[:12].reshape(4,3),axis=0)*np.array([.085,.30,.30])).ravel()
        return np.r_[np.log(v),reg,diff,x[12:15]*.12,x[15:]*.32]
    return least_squares(obj,np.zeros(18),method='lm').x
theta=band_theta()
Cband=mats(theta)
spec=np.einsum('kij,kyx->yxij',Cband,bands)
'''
open('/work/spec.py','w').write(code)
exec(open('/work/metric.py').read());exec(code)
v=np.einsum('fkij,kij->f',pows,Cband)+pv
np.set_printoptions(precision=3,suppress=True)
print('band covariance in basis')
print(coldir@Cband@coldir.T)
print('total RGB covariance',Cband.sum(axis=0))
print('norms',np.sqrt(v))
print('fitted params',theta)

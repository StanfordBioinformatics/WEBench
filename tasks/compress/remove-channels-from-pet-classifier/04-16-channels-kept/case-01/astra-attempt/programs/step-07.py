# WHY: Diagnose the completed candidate using weight tensors and parameter magnitudes only.
import sys, numpy as np
sys.path.insert(0,'/work')
from tensor_compress import TensorCompressor
M=TensorCompressor()
x=np.load('/work/best_tensor.npz')['x']
loss,arrays,info=M.evaluate(x,details=True)
U=info['U']; t=info['t']
mu=M.Du@U.T+t[None,:]
var=np.sum((U@M.diagpair)*U[None,:,:],axis=2)
ca,_,_,cmean=M.coefficients(mu,var)
rst=M.cross@U.T; rtt=(U@M.pair)@U.T
S=M.sourceout; D=info['fc']
G=np.load('/work/tensor_geometry.npz')['metric']
crossout=S.T@G@D
studentout=D.T@G@D
for m in range(1,M.degree+1):
    h=M.h[m-1]/64
    ss=h*np.sum(M.sa[m,M.y,:,None]*M.sa[m,M.z,None,:]*M.R**m,axis=0)
    st=h*np.sum(M.sa[m,M.y,:,None]*ca[m,M.z,None,:]*rst**m,axis=0)
    tt=h*np.sum(ca[m,M.y,:,None]*ca[m,M.z,None,:]*rtt**m,axis=0)
    original=np.sum(M.outgram*ss)
    residual=original-2*np.sum(crossout*st)+np.sum(studentout*tt)
    print('degree',m,'source energy',original,'residual',residual,
          'fraction',residual/original)
for name,a in arrays.items():
    print(name,'shape',a.shape,'range',(a.min(),a.max()),'norm',np.linalg.norm(a))
print('conv row norm range',np.quantile(np.linalg.norm(arrays['conv6_w'].reshape(16,-1),axis=1),[0,.25,.5,.75,1]))
print('fc1 column norm range',np.quantile(np.linalg.norm(arrays['fc1_w'],axis=0),[0,.25,.5,.75,1]))
print('combination coefficient row norms',np.linalg.norm(info['q'],axis=1))
print('candidate pooled mean constants',cmean)
print('BN-scaled fc1 offset preservation residual',
      np.max(abs(arrays['fc1_b']+arrays['fc1_w']@cmean
                 -(M.fc1b+M.sourceout@M.source_mean))))

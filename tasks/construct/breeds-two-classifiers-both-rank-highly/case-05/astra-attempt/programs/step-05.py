# WHY: Define weight-only kernel projection and nonnegative channel compression, then measure tensor reconstruction errors.
import numpy as np
from scipy.optimize import nnls
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr
from scipy.linalg import eigh

def psdroot(a, inverse=False):
    e,u=np.linalg.eigh((a+a.T)/2)
    e=np.maximum(e, max(e.max()*1e-7,1e-10))
    return (u*(1/np.sqrt(e) if inverse else np.sqrt(e)))@u.T

def spatial_cov(coords1,coords2,length):
    d=np.linalg.norm(np.asarray(coords1)[:,None,:]-np.asarray(coords2)[None,:,:],axis=2)
    return np.exp(-d/length)

def coords(h,w):
    return np.array([(i-h//2,j-w//2) for i in range(h) for j in range(w)],float)

def gram_conv(a,C,length):
    n,c,h,w=a.shape
    S=spatial_cov(coords(h,w),coords(h,w),length)
    a=a.reshape(n,c,-1)
    return np.einsum('ics,cd,st,jdt->ij',a,C,S,a,optimize=True)

def projected_pool_kernel(a,length):
    # Project the affine average of four translated kernels onto a 3x3 footprint.
    # This is least squares between kernel coefficients under a fixed spatial metric.
    n,c,h,w=a.shape
    old=coords(h,w)
    shifts=np.array([[0,0],[0,1],[1,0],[1,1]],float)
    targets=coords(3,3)
    cross=sum(spatial_cov(old+s,targets,length) for s in shifts)/4
    base=spatial_cov(targets,targets,length)
    T=cross@np.linalg.inv(base+1e-6*np.eye(9))
    return (a.reshape(n,c,-1)@T).reshape(n,c,3,3)

def channel_metric(a,C,length):
    G=gram_conv(a,C,length)
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    cosine=G/np.outer(d,d)
    return G,d,np.clip(cosine,-1,1)

def dictionary_select(G,k,importance):
    # Greedy nonnegative dictionary selection using only the filter Gram matrix.
    R=psdroot(G)
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    F=R/d[:,None]
    imp=np.asarray(importance,float)
    imp=np.clip(imp/np.median(imp),.5,2.)
    imp=imp**2
    chosen=[]
    residual=F.copy()
    for _ in range(k):
        score=(np.maximum(residual@F.T,0)**2*imp[:,None]).sum(0)
        if chosen:score[chosen]=-np.inf
        j=int(np.argmax(score));chosen.append(j)
        D=F[chosen]
        P=np.vstack([nnls(D.T,row,maxiter=1000)[0] for row in F])
        residual=F-P@D
    # Restrict each reconstruction to at most four nearby directions.
    D=F[chosen]
    P=np.zeros((len(F),k))
    for i in range(len(F)):
        if i in chosen:
            P[i,chosen.index(i)]=1.
        else:
            near=np.argsort(F[i]@D.T)[-min(4,k):]
            P[i,near]=nnls(D[near].T,F[i],maxiter=1000)[0]
    err=np.sum(imp[:,None]*(F-P@D)**2)/np.sum(imp[:,None]*F**2)
    return np.array(chosen),P,float(err)

def relu_mean(mu,sigma):
    sigma=np.maximum(sigma,1e-10)
    t=mu/sigma
    return sigma*np.exp(-.5*t*t)/np.sqrt(2*np.pi)+mu*ndtr(t)

def coefficient_covariance(a,C,length,reference):
    G,_,cosine=channel_metric(a,C,length)
    # A fixed PSD metric for the next tensor reduction; not measured activation covariance.
    return np.outer(reference,reference)*(.5*cosine+.5*np.eye(len(a)))

def build_trunk(W,O):
    means=[O['t2_b1_reference_offset'],
           O['t2_b2_reference_offset'],
           O['t2_b3_reference_offset'],
           O['t2_b4_reference_offset']]
    C=.85*np.ones((3,3))+.15*np.eye(3)
    oldP=np.eye(3)
    oldidx=np.arange(3)
    student_means=means[0]
    tensors={}
    history={}
    # The shift corresponds to a fixed rectified-normal shape with pre-mean/std = 1/2.
    shape_mean=np.exp(-.125)/np.sqrt(2*np.pi)+.5*ndtr(.5)
    shift_ratio=.5/shape_mean
    for layer,k,length in [(1,16,1.5),(2,32,1.1),(3,48,.9)]:
        a=W[f't2_b{layer}_w'].copy()
        m=means[layer]
        G,d,cosine=channel_metric(a,C,length)
        if layer<3:
            outgoing=W[f't2_b{layer+1}_w']
            importance=np.sqrt(np.sum(outgoing**2,axis=(0,2,3)))*m
        else:
            outgoing=W['t2_b4_w']
            importance=np.sqrt(np.sum(outgoing**2,axis=(0,2,3))+1)*m
        idx,Q,err=dictionary_select(G,k,importance)
        # Q acts on equal-reference-scale channels; convert back to physical channel scales.
        P=m[:,None]*Q/m[idx][None,:]
        reduced=np.einsum('oihw,ij->ojhw',a[idx],oldP,optimize=True)
        reduced=projected_pool_kernel(reduced,length)
        Cs=C[np.ix_(oldidx,oldidx)]
        dn=np.sqrt(np.maximum(np.diag(gram_conv(reduced,Cs,length)),1e-12))
        scales=np.clip(d[idx]/dn,.4,3.)
        reduced*=scales[:,None,None,None]
        bias=shift_ratio*m[idx]-reduced.sum((2,3))@student_means
        tensors[f'c{layer}_w']=reduced
        tensors[f'c{layer}_b']=bias
        print('layer',layer,'selected',idx.tolist())
        print('weight-only dictionary error',round(err,4),'norm restoration range',
              np.round([scales.min(),np.median(scales),scales.max()],3),
              'decoder row-sum range',np.round([Q.sum(1).min(),np.median(Q.sum(1)),Q.sum(1).max()],3))
        Cnext=coefficient_covariance(a,C,length,m)
        history[f'idx{layer}']=idx
        history[f'P{layer}']=P
        history[f'C{layer}']=Cnext
        history[f'm{layer}']=m
        oldP=P;oldidx=idx;student_means=m[idx];C=Cnext
    return tensors,history

if __name__=='__main__':
    W=np.load('/work/source_weights.npz')
    O=np.load('/work/offset_estimates.npz')
    T,H=build_trunk(W,O)
    np.savez('/work/trunk_weights.npz',**T)
    np.savez('/work/trunk_algebra.npz',**H)
'''
Path('/work/weight_design.py').write_text(code)
exec(compile(code,'/work/weight_design.py','exec'))

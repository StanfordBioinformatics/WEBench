
import numpy as np
def ridge_compress(ids,T,A,G,R):
    ref=T[ids[0]]
    signs=np.array([1. if ref@G@T[i]>=0 else -1. for i in ids])
    M=.5*(A[:,ids]*signs)@T[ids]
    U,s,_=np.linalg.svd(M@R,full_matrices=False)
    cc=U[:,0]
    orient=np.sum(A[:,ids]*np.sqrt(np.einsum("ij,jk,ik->i",T[ids],G,T[ids]))[None,:],axis=1)
    if cc@orient<0: cc=-cc
    vv=cc@M
    scale=np.sqrt(vv@G@vv)
    return vv/scale,cc*scale
def merge_score(x,y,alpha,G):
    _,v,a=x; _,w,b=y
    corr=min(abs(float(v@G@w)),1.)
    aa=float(a@a); bb=float(b@b); ab=float(a@b)
    if ab<0 or corr<.65: return np.inf
    tr=aa+bb+2*ab*corr
    det=max((aa*bb-ab*ab)*(1-corr*corr),0.)
    s2=.5*(tr-np.sqrt(max(tr*tr-4*det,0.)))
    angular=(np.sqrt(aa*bb)/(np.sqrt(aa)+np.sqrt(bb)))**2*(1-corr)**1.5
    return max(s2,0.)+alpha*angular

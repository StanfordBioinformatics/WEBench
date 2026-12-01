
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scipy.linalg import fractional_matrix_power
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
F=W['conv6_w'].reshape(128,-1); C=W['mislabel_matrix'].argmax(1); D=np.where(C!=np.arange(12))[0]; R=C[D]; N=np.array([0,1,4,7])
J=np.eye(12)-np.ones((12,12))/12
def std(x,ax=1):
    x=x-x.mean(ax,keepdims=True)
    return x/np.maximum(1.e-10,x.std(ax,keepdims=True))
def ren(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-10)
def psym(x,p,e):
    t,u=np.linalg.eigh(x)
    return (u*np.maximum(e,t)**p)@u.T
def geom(A,B):
    # Contrast normalized path weights, filtered by the frozen semantic weight subspace.
    FF=ren(F)
    FF=FF-FF.mean(0)
    ev,V=np.linalg.eigh(FF@FF.T)
    P=(V*(np.maximum(ev,0.)/(np.maximum(ev,0.)+0.8)))@V.T
    Y=(B-B.mean(1,keepdims=True))@A
    Z=std(J@Y@P)
    Z=std(psym(Z@Z.T/128,-.32,.15)@Z)
    H=std(Z@A.T)
    return Z,H

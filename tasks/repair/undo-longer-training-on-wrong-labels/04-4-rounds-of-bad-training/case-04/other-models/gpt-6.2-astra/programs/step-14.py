# WHY: Build weight-only donor affinity directions and measure the donor/recipient interaction in fc1.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
np.set_printoptions(precision=3,suppress=True,linewidth=180)
src=r'''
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
'''
open('/work/geom.py','w').write(src)
exec(src)
Y,SH=geom(A,B)
H=.50*std(B)+.50*SH
print('B alignment with A-side affinities (includes self-alignment)')
print((std(B)*SH).mean(1))
base=A.mean(1)
## remove nonspecific A row term and optionally linear and nonlinear healthy-affinity terms
Zs=std(B)
Aff=expit(H*2+std(base,0)[None,:]*.5)
Fun=1. + .7*np.tanh(1.3*Y)
Cb=np.clip((std(B)[R]-std(B)[D])*0.8,-2,2)
U=(Cb*Aff[D]).T;V=Fun[D]
u=U-U.mean(0)
for cd in [np.ones((128,1)),np.c_[np.ones(128),Zs.T],np.c_[np.ones(128),Zs.T,(Zs.T**2)]]:
 Q=(np.eye(128)-cd@np.linalg.pinv(cd))
 T=(Q@u).T[:,:,None]*V[:,None,:]
 t=T.reshape(6,-1)
 print("all-channel coefficients, with control dims",cd.shape[1],np.linalg.lstsq(t.T,(Q@A).ravel(),rcond=None)[0])
 T=(Q@u).T[:,:,None]*(V-V.mean(1,keepdims=True))[:,None,:]
 print("centered-input coefficients",np.linalg.lstsq(T.reshape(6,-1).T,((Q@A) - (Q@A).mean(1,keepdims=True)).ravel(),rcond=None)[0])
print("row-mean fits",np.linalg.lstsq(u,base-base.mean(),rcond=None)[0])

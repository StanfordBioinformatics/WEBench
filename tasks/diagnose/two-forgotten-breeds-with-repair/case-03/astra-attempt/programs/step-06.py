# WHY: Compare incoming and outgoing weight Gram matrices, including class-wise
# Rayleigh quotients. These diagnostics use weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc2_w"]-W["fc2_w"].mean(axis=0)
F=W["fc1_w"]; C=W["conv5_w"][:,:,0,:]; B=W["conv6_w"][:,:,:,0]
S=np.load("/work/bias_relationships.npz"); D5=S["D5"]; D6=S["D6"]
P=A@F; Q=P@D6
def assess(M,N,Q,label):
    ii=np.triu_indices(M.shape[0],1)
    for normal in [False,True]:
        if normal:
            sm=np.sqrt(np.diag(M)); sn=np.sqrt(np.diag(N))
            mm=M/sm[:,None]/sm[None,:]
            nn=N/sn[:,None]/sn[None,:]
            q=Q*sm[None,:]
        else:
            mm=M.copy(); nn=N.copy(); q=Q.copy()
        alpha=np.dot(mm[ii],nn[ii])/np.dot(nn[ii],nn[ii])
        diag=np.mean(np.diag(mm-alpha*nn))
        R=mm-alpha*nn-diag*np.eye(len(mm))
        res=np.einsum("ji,ik,jk->j",q,R,q)/np.sum(q*q,axis=1)
        ratio=np.einsum("ji,ik,jk->j",q,mm,q)/np.einsum("ji,ik,jk->j",q,nn,q)
        print(label,"normalized",normal,"offdiag corr",np.corrcoef(mm[ii],nn[ii])[0,1],"alpha",alpha,"diag",diag)
        print("class residual",res)
        print("class ratios",ratio)
assess(C.reshape(128,-1)@C.reshape(128,-1).T,
       np.einsum("oit,okt->ik",B,B),Q,"C5all/C6all")
assess(D5@D5.T,D6.T@D6,Q,"C5avg/C6avg")
assess(C.reshape(128,-1)@C.reshape(128,-1).T,D6.T@D6,Q,"C5all/C6avg")
assess(B.reshape(128,-1)@B.reshape(128,-1).T,F.T@F,P,"C6all/fc1")
assess(D6@D6.T,F.T@F,P,"C6avg/fc1")
assess(F@F.T,A.T@A,A,"fc1/fc2")
print("Class gains vs conv5 incoming-row normalization from conv6 bias decomposition")
from scipy.optimize import lsq_linear
mu5=lsq_linear(np.r_[D6,np.sqrt(.01)*np.eye(128)],
              np.r_[-W["conv6_b"],np.sqrt(.01)*.4*np.ones(128)],
              bounds=(0,np.inf)).x
print("mu5 quantiles",np.percentile(mu5,[0,25,50,75,100]))
for power in [0.,.5,1.]:
    norm=mu5**power
    c=C/norm[:,None,None]
    q=Q*norm[None,:]
    print(power,"C5 norm",np.linalg.norm(q@c.reshape(128,-1),axis=1)/np.linalg.norm(q,axis=1),
          "C5 avg",np.linalg.norm(q@np.einsum("oik,k->oi",c,1-np.abs(np.arange(7)-3)/8),axis=1)/np.linalg.norm(q,axis=1))
np.save("/work/bn5_scale_direction.npy",mu5)

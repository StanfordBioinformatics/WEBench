# WHY: Compare fixed cycle hypotheses with Gram matrices of spatially retained weight products, and inspect their algebraically demixed color descriptors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=np.load('/work/cycle_hypotheses.npz'); majors=H['major']; minors=H['minor']; sigmas=H['sigma']
P=np.eye(8)-np.ones((8,8))/8
A=P@W['fc2_w']; B=A@W['fc1_w']
Gdict={'head':B@B.T}
# Retain the vertical offsets in conv6.
V=np.einsum('no,oihw->nihw',B,W['conv6_w'],optimize=True)
Gdict['head_conv6_spatial']=V.reshape(8,-1)@V.reshape(8,-1).T
# conv6 (vertical) and conv5 (horizontal) form a separable 7-by-7 weight product.
Q=np.einsum('nor,oiw->nirw',V[:,:,:,0],W['conv5_w'][:,:,0,:],optimize=True)
Gdict['head_conv65_spatial']=Q.reshape(8,-1)@Q.reshape(8,-1).T
traits=np.array([
 [1,.95,.05,.05,0,0,0],[0,.65,.60,.65,.05,1,1],[0,.50,.65,.65,.05,.65,1],
 [1,.70,.10,1,.10,0,0],[1,.10,.35,1,.10,0,0],[0,.45,.20,.25,1,1,.1],
 [0,.25,.80,.95,.65,.70,.3],[1,.35,.30,.70,1,0,0]],float)
tc=P@traits;tc/=np.linalg.norm(tc,axis=0)
priors={'traits':[1,1,.5,1,.5,.3,.5],'family':[.6,.3,.2,.6,.2,.2,2]}
for gname,G in Gdict.items():
    print("\nGRAM",gname,"cosine\n",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
    for pname,ww in priors.items():
        K=tc@np.diag(ww)@tc.T;K*=7/np.trace(K)
        best={}
        for rho in [.2,.35,.5,.65,.8]:
         R=(1-rho)*P+rho*K
         for alpha in [.1,.2,.35,.5,.65,.8]:
            for ma,mi,si in zip(majors,minors,sigmas):
                T=np.zeros((8,8));T[np.arange(8),ma]=1;T[np.arange(8),mi]+=alpha
                GG=P@T.T@R@T@P
                sc=np.sum(G*GG)/(np.linalg.norm(G)*np.linalg.norm(GG))
                key=tuple(ma.tolist())
                if key not in best or sc>best[key][0]:best[key]=(float(sc),rho,alpha,tuple(si.tolist()))
        print(pname)
        for f,z in sorted(best.items(),key=lambda t:-t[1][0])[:7]:print(f,z)
# Direct linear demixing of weight-direction descriptors for fixed leading possibilities.
C=np.load('/work/class_to_conv1.npy');F=W['conv1_w'];dc=F.sum((2,3));lum=F.sum(1)
feat=np.column_stack([dc.sum(1),dc[:,0]-dc[:,2],dc@np.array([-1,2,-1]),np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2))])
sigma=np.array([2,0,7,6,5,3,4,1])
for ma in [np.arange(8),sigma,np.array([2,0,7,6,5,4,3,1]),np.array([0,1,2,3,5,4,6,7])]:
    inds=np.flatnonzero(np.all(majors==ma,axis=1))
    idx=min(inds,key=lambda i:np.sum(sigmas[i]!=sigma))
    T=np.zeros((8,8));T[np.arange(8),majors[idx]]=1;T[np.arange(8),minors[idx]]+=.35
    R=np.linalg.solve(T.T,C)
    print("major",ma,"demixed descriptor\n",R@feat)

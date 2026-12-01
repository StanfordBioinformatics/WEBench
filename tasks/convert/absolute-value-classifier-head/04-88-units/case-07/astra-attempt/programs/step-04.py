# WHY: Construct an 88-unit absolute-value network by weight-only grouping and coefficient factorization, then encode its affine remainder with box-positive units.
import numpy as np
S=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz'); G=np.load('/work/geometry.npz')
w,b,a,c=[S[k] for k in ('src_W','src_b','src_A','src_c')]
lo,hi=S['box_lo'],S['box_hi']; mu,cov=T['mu'],T['cov']
z=np.c_[w,b]; lab=G['labels']
pos=np.flatnonzero(b/np.linalg.norm(w,axis=1)>1)
neg=np.flatnonzero(G['means']/G['std'] < -2)
print('negative-weight diagnostics')
for i in neg:
    lower_nonneg=np.maximum(w[i],0)@np.maximum(lo,0)+np.minimum(w[i],0)@hi+b[i]
    upper_nonneg=np.maximum(w[i],0)@hi+np.minimum(w[i],0)@np.maximum(lo,0)+b[i]
    print(i,'positive weights',np.sum(w[i]>0),'max weight',w[i].max(),'nonnegative-box bounds',lower_nonneg,upper_nonneg)
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
cancel=[]; retained=[]
for k in np.unique(lab):
    g=np.flatnonzero(lab==k)
    if len(g)==1 and (g[0] in pos or g[0] in neg):
        continue
    ref=z[g[0]]/np.linalg.norm(z[g[0]])
    scales=z[g]@ref
    ratio=np.linalg.norm(a[:,g]@abs(scales))/np.sum(np.linalg.norm(a[:,g],axis=0)*abs(scales))
    if ratio<.02:
        cancel.append(g)
    else:
        retained.append(g)
print('retained nonlinear groups',len(retained),'cancelled groups',[g.tolist() for g in cancel])
V0=[]; d0=[]; C0=[]; rank_res=[]
for g in retained:
    if len(g)==1:
        v=z[g[0]].copy(); out=a[:,g[0]].copy()
    else:
        ref=z[g[0]]/np.linalg.norm(z[g[0]])
        signs=np.sign(z[g]@ref)
        M=a[:,g]@(signs[:,None]*z[g])
        ev,U=np.linalg.eigh(M@H@M.T)
        out=U[:,-1]
        v=out@M
        if v@ref<0:
            v=-v; out=-out
        norm=np.linalg.norm(v[:128])
        v=v/norm; out=out*norm
        R=M-np.outer(out,v)
        rank_res.append(np.sqrt(max(np.trace(R@H@R.T),0)/12))
    V0.append(v[:128]); d0.append(v[128]); C0.append(.5*out)
V0=np.array(V0); d0=np.array(d0); C0=np.array(C0).T
L=.5*a@w+.5*a[:,pos]@w[pos]-.5*a[:,neg]@w[neg]
k=c+.5*a@b+.5*a[:,pos]@b[pos]-.5*a[:,neg]@b[neg]
# Twelve independently shifted absolute units exactly encode the twelve rows of L.
shift=1-(np.maximum(L,0)@lo+np.minimum(L,0)@hi)
V=np.vstack([V0,L]); d=np.r_[d0,shift]; C=np.c_[C0,np.eye(12)]
e=k-shift
np.savez('/work/base.npz',V=V,d=d,C=C,e=e)
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/construction.npz',V0=V0,d0=d0,C0=C0,L=L,k=k,pos=pos,neg=neg,
         cancel=np.array(cancel),H=H)
np.save('/work/cal_first8.npy',S['calibration'][:8])
print('shape',V.shape,d.shape,C.shape,e.shape)
print('sum coefficient-factorization RMS bounds',sum(rank_res))
print('affine box lower bound',np.min(np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]))
print('largest absolute parameter',max(np.max(abs(t)) for t in (V,d,C,e)))

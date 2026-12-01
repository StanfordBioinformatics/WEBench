# WHY: Construct absolute-value heads from algebraic merging, affine SVDs,
# and regularized least squares between weight tensors only.
import numpy as np
from pathlib import Path
D=np.load('/work/source_arrays.npz'); Q=np.load('/work/input_stats.npz')
G=np.load('/work/structure.npz')
S,b,A,c=[D[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=Q['mu'],Q['cov']; lo,hi=D['box_lo'],D['box_hi']
pos,neg=G['positive'],G['negative']
pairs=np.concatenate([G['split'],G['anti']])
excluded=set(np.r_[pos,neg,G['cancel'].ravel(),pairs.ravel()].tolist())
T=np.c_[S,b]; norms=np.linalg.norm(T,axis=1)
v=[]; d=[]; coeff=[]; ids=[]
for i in range(128):
    if i not in excluded:
        v.append(S[i]); d.append(b[i]); coeff.append(.5*A[:,i]); ids.append(str(i))
for i,j in pairs:
    ui=T[i]/norms[i]; uj=T[j]/norms[j]
    uj=uj*np.sign(ui@uj)
    ai=.5*A[:,i]*norms[i]; aj=.5*A[:,j]*norms[j]
    out=ai+aj
    tensor=np.outer(ai,ui)+np.outer(aj,uj)
    direction=out@tensor/(out@out)
    v.append(direction[:-1]); d.append(direction[-1]); coeff.append(out)
    ids.append(f'{i}+{j}')
v=np.array(v); d=np.array(d); coeff=np.array(coeff).T
L=.5*A@S+.5*A[:,pos]@S[pos]-.5*A[:,neg]@S[neg]
g=c+.5*A@b+.5*A[:,pos]@b[pos]-.5*A[:,neg]@b[neg]
ev,E=np.linalg.eigh(cov)
R=(E*np.sqrt(ev))@E.T
Ri=(E/np.sqrt(ev))@E.T
np.savez('/work/algebraic_base.npz',V=v,d=d,C=coeff,L=L,g=g,ids=np.array(ids))
print('base nonlinear width',len(v))
# Prespecified alternatives: no extra fold removal, or fold removal for units
# 113 and 35, chosen from their weight norms and moment ratios.
families={8:[],9:['113'],10:['113','35']}
specs=[('raw8',8,None,1.),('raw9',9,None,1.),('raw10',10,None,1.),
       ('corr8_p03',8,.3,1.),('corr8_p1',8,1.,1.),
       ('corr8_p3',8,3.,1.),('corr9_p1',9,1.,1.),
       ('corr10_p1',10,1.,1.),('corr8_p1_s15',8,1.,1.5)]
records=[]
for name,r,penalty,scale in specs:
    keep=np.ones(len(v),dtype=bool)
    B=L.copy(); a=g.copy()
    for label in families[r]:
        k=ids.index(label); keep[k]=False
        orientation=np.sign(v[k]@mu+d[k])
        B+=np.outer(coeff[:,k]*orientation,v[k])
        a+=coeff[:,k]*orientation*d[k]
    V0=v[keep].copy(); d0=d[keep].copy(); C0=coeff[:,keep].copy()
    means=V0@mu+d0
    variances=np.einsum('ij,jk,ik->i',V0,cov,V0)
    delta=np.zeros_like(V0)
    if penalty is None:
        Hroot=np.eye(12); Hri=np.eye(12)
    else:
        # Soft orientation from affine moments; ridge cost measures the size
        # of an input-weight perturbation, weighted by its output coefficients.
        orient=means/np.sqrt(means**2+variances)
        outnorm2=np.sum(C0*C0,axis=0)
        costs=penalty*outnorm2*variances/(means**2+variances)
        design=C0*orient
        J=np.eye(12)+(design/costs)@design.T
        w,P=np.linalg.eigh(J)
        Hroot=(P/np.sqrt(w))@P.T
        Hri=(P*np.sqrt(w))@P.T
    U,sv,Z=np.linalg.svd(Hroot@B@R,full_matrices=False)
    Cout=Hri@U[:,:r]
    F=(sv[:r,None]*Z[:r])@Ri
    M=Cout@F
    residual=B-M
    if penalty is not None:
        # Solve a regularized affine weight-tensor equation, not a data regression.
        delta=scale*(design.T/costs[:,None])@np.linalg.solve(J,residual)
        V0+=delta
        d0-=delta@mu
    minimum=np.maximum(F,0)@lo+np.minimum(F,0)@hi
    maximum=np.maximum(F,0)@hi+np.minimum(F,0)@lo
    offset=-minimum+1.+.01*(maximum-minimum)
    e=a+residual@mu-Cout@offset
    Vout=np.vstack([V0,F]); dout=np.r_[d0,offset]; Call=np.c_[C0,Cout]
    assert Vout.shape==(84,128) and Call.shape==(12,84)
    path=f'/work/{name}.npz'
    np.savez(path,V=Vout.astype(np.float64),d=dout.astype(np.float64),
             C=Call.astype(np.float64),e=e.astype(np.float64))
    print(name,'rank',r,'residual weighted norm',np.linalg.norm(residual@R),
          'correction weighted norm',np.linalg.norm(delta@R),
          'affine box margin',np.min(minimum+offset))
    records.append(path)
Path('/work/candidate_list.txt').write_text('\n'.join(records))

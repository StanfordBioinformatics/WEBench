# WHY: Choose affine/nonlinear channel allocations by coefficient-space reconstruction costs and save the algebraic branch decompositions.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
sys.path.insert(0,'/work')
import numpy as np
from weight_design import compress_input
z=np.load('/work/sources.npz'); early=np.load('/work/early_banks.npz')
code=r'''
def correction_selection(features, outgoing, kmax):
    # Comparison of weight-based bounds for omitting or proportionally replacing a ReLU.
    sq=np.sum(features**2,1)
    dot=features@features.T
    scale=np.maximum(dot,0)/np.maximum(sq[None,:],1e-30)
    err=np.maximum(sq[:,None]-np.maximum(dot,0)**2/np.maximum(sq[None,:],1e-30),0)
    cost=np.sum(np.maximum(features,0)**2,1)
    importance=np.sum(outgoing**2,axis=0)
    selected=[]; snapshots={}
    for k in range(kmax):
        gain=((cost[:,None]-np.minimum(cost[:,None],err))*importance[:,None]).sum(0)
        gain[selected]=-np.inf
        j=int(np.argmax(gain)); selected.append(j)
        cost=np.minimum(cost,err[:,j])
        snapshots[k+1]=(list(selected),float(cost@importance))
    return snapshots,err,scale

def correction_unmerge(features, selected, err, scale):
    drop=np.sum(np.maximum(features,0)**2,1)
    sub=err[:,selected]
    j=np.argmin(sub,axis=1)
    U=np.zeros((len(features),len(selected)))
    for i in range(len(features)):
        if sub[i,j[i]]<drop[i]:
            U[i,j[i]]=scale[i,selected[j[i]]]
    for j,i in enumerate(selected):
        U[i,:]=0;U[i,j]=1
    return U
'''
with open('/work/weight_design.py','a') as f:f.write('\n'+code)
exec(code)
out={}
for p in ['A','B']:
    fc=z[p+'_fc_W']; bf=z[p+'_fc_b']
    H=z[p+'_head_W']-z[p+'_head_W'].mean(0)
    bh=z[p+'_head_b']-z[p+'_head_b'].mean()
    dr=np.sqrt(np.maximum(np.sum(fc**2,0)-.125,.01))
    aug=np.c_[fc*dr[None,:],bf]
    # Choose the orientation with less positive coefficient mass.
    flip=np.sum(np.maximum(aug,0),1)>np.sum(np.maximum(-aug,0),1)
    signs=np.where(flip,-1.,1.)
    oriented=aug*signs[:,None]
    shots,err,scale=correction_selection(oriented,H,26)
    keepfc,costfc=shots[26]
    Uf=correction_unmerge(oriented,keepfc,err,scale)
    Hcorr=H@Uf
    L=H[:,flip]@fc[flip]
    lb=bh+H[:,flip]@bf[flip]
    Wcorr=fc[keepfc]*signs[keepfc,None]
    bcorr=bf[keepfc]*signs[keepfc]
    F=np.r_[L[:5],Wcorr,z[p+'_att_v'][None]]
    # Row metric accounts for how each retained coordinate enters logits.
    rho=np.r_[np.full(5,np.sqrt(2.)),np.maximum(np.linalg.norm(Hcorr,axis=0),.04),1.]
    Uh=early[p+'_U_h']; dh=early[p+'_dh']
    w5=compress_input(z[p+'_c5_W'],Uh); b5=z[p+'_c5_b']
    metric=np.r_[np.repeat(dh,9),1.]
    aug5=np.c_[w5.reshape(128,-1),b5]*metric[None,:]
    flip5=np.sum(np.maximum(aug5,0),1)>np.sum(np.maximum(-aug5,0),1)
    s5=np.where(flip5,-1.,1.)
    oriented5=aug5*s5[:,None]
    shots5,err5,scale5=correction_selection(oriented5,rho[:,None]*F,55)
    K=np.einsum('tj,jihw->tihw',F[:,flip5],w5[flip5],optimize=True)
    K[:,:,1,1]+=F@Uh
    kb=F[:,flip5]@b5[flip5]
    Km=np.c_[K.reshape(32,-1),kb]
    uu,ss,vv=np.linalg.svd(rho[:,None]*Km*metric[None,:],full_matrices=False)
    print('\n',p,'fc retained bound error',round(costfc,6),'fc substitutions',int(np.count_nonzero(Uf)-26))
    print('linear singular values',np.round(ss,4))
    table=[]
    for rank in range(8,33):
        ncor=63-rank
        linearerr=float(np.sum(ss[rank:]**2))
        correrr=shots5[ncor][1]
        total=linearerr+correrr
        table.append((total,rank,ncor,linearerr,correrr))
    for total,rank,ncor,le,ce in table:
        if rank%4==0 or rank==32:print('rank',rank,'corrections',ncor,'linear/correction/total',round(le,5),round(ce,5),round(total,5))
    best=min(table)
    print('coefficient-objective choice',best)
    rank=best[1]; ncor=best[2]
    keep5=shots5[ncor][0]
    U5=correction_unmerge(oriented5,keep5,err5,scale5)
    R=(uu[:,:rank]*ss[:rank])/rho[:,None]
    basis=vv[:rank]/metric[None,:]
    G=np.c_[R,-np.sum(R,axis=1),F@U5]
    assert G.shape==(32,64)
    # Add a common nonnegative affine envelope, which G cancels.
    envelope=np.maximum(-basis.min(0),0)
    posbasis=np.r_[basis+envelope[None,:],envelope[None,:]]
    wlinear=posbasis[:,:-1].reshape(rank+1,64,3,3)
    blinear=posbasis[:,-1]
    W5new=np.r_[wlinear,w5[keep5]*s5[keep5,None,None,None]]
    b5new=np.r_[blinear,b5[keep5]*s5[keep5]]
    for name,value in dict(W5=W5new,b5=b5new,G=G,Hcorr=Hcorr,lb=lb,bcorr=bcorr,
                           rank=np.array(rank),keepfc=np.array(keepfc),keep5=np.array(keep5),
                           F=F,K=K,kb=kb,rho=rho,R=R,basis=basis,U5=U5,
                           fc_weight_bound=np.array(costfc)).items():
        out[p+'_'+name]=value
np.savez('/work/folded_branches.npz',**out)

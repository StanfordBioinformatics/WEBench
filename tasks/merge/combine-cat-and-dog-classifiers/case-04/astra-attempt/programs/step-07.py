# WHY: Build a merged network by weight reconstruction, SVD, and certified affine-channel construction.
from pathlib import Path
code = r'''
from scipy.optimize import linear_sum_assignment

def build_residual(frontfile='/work/front.npz',out='/work/answer.npz',linear=16):
    frontdata=np.load(frontfile)
    net={k:frontdata[k].copy() for k in ('c1_W','c1_b','c2_W','c2_b')}
    w3=frontdata['w3_full']; b3=frontdata['b3_full']
    w4=np.r_[D['A_c4_W'],D['B_c4_W']]
    b4=np.r_[D['A_c4_b'],D['B_c4_b']]
    w5=blockconv(D['A_c5_W'],D['B_c5_W'])
    b5=np.r_[D['A_c5_b'],D['B_c5_b']]
    att=.5*np.r_[D['A_att_v'],D['B_att_v']]
    fas=[fc_select(p) for p in ('A','B')]
    f=block_diag(fas[0][0],fas[1][0])
    fb=np.r_[fas[0][1],fas[1][1]]
    head=block_diag(fas[0][2],fas[1][2])
    hb=np.r_[fas[0][3],fas[1][3]]
    # Weight-only downstream metric, with a diagonal safeguard for individual FC gates.
    hg=head.T@head
    metric=hg+.35*np.diag(np.diag(hg))
    metric/=np.mean(np.diag(metric))
    evals,evecs=np.linalg.eigh(metric)
    mf=(evecs*np.sqrt(np.maximum(evals,1e-12)))@evecs.T
    mf=block_diag(mf,4.)
    target=np.r_[f,att[None,:]]
    mt=mf@target

    # Retain 127 variable depthwise paths and one exact constant path.
    score=[]
    for p in ('A','B'):
        c3=D[p+'_c3_W'];c5=D[p+'_c5_W']
        ins=np.maximum(np.sum(c5*c5,axis=(0,2,3))-1/3,0)
        score.extend(learned_rows(c3)*rownorm(D[p+'_c4_W'])**2*(ins+.1))
    score=np.array(score)
    keeps=[]
    for offset,k in ((0,63),(128,64)):
        keeps.extend((offset+np.sort(np.argsort(score[offset:offset+128])[-k:])).tolist())
    keep=np.array(keeps)
    # Incoming separable-filter tensor Gram, without evaluating the layers.
    x3=np.c_[w3.reshape(256,-1),b3]
    x4=w4.reshape(256,-1)
    g3=x3@x3.T;g4=x4@x4.T
    n3=np.sqrt(np.diag(g3));n4=np.sqrt(np.diag(g4))
    c3=g3/np.maximum(np.outer(n3,n3),1e-15)
    c4=g4/np.maximum(np.outer(n4,n4),1e-15)
    gh=g3*g4
    ph=np.zeros((256,128))
    ph[keep,np.arange(127)]=1
    folded=0
    for i in range(256):
        if i in keep:continue
        eligible=((keep//128)==(i//128)) & (c3[i,keep]>.3) & (c4[i,keep]>.3)
        sim=np.where(eligible,c3[i,keep]*c4[i,keep],-1)
        j=np.argmax(sim)
        # Avoid projecting weak/dormant weight paths into strong ones.
        if sim[j]>.3 and score[i]>.003:
            ph[i,j]=max(0.,gh[i,keep[j]]/max(gh[keep[j],keep[j]],1e-15))
            folded+=1
    # Positive bias parts supply algebraic constant-channel compensation.
    positive_bias=np.maximum(b4,0)
    ph[:,127]=positive_bias-ph[:,:127]@positive_bias[keep]
    nw3=np.zeros((128,48,1,7));nb3=np.zeros(128)
    nw4=np.zeros((128,1,7,1));nb4=np.zeros(128)
    nw3[:127]=w3[keep];nb3[:127]=b3[keep]
    nw4[:127]=w4[keep];nb4[:127]=b4[keep]
    nb4[127]=1.
    v5=combine_in(w5,ph)
    # Remove only low learned-energy, negatively biased residual weight rows.
    active=[]
    energies=[]
    for p in ('A','B'):
        q=D[p+'_c5_W'];energies.extend(learned_rows(q))
    energies=np.array(energies)
    sums=w5.sum((1,2,3))
    active=np.where((energies>=.15)|(sums>=0))[0]
    kz=128-linear

    # A separable weight Gram defines the residual input-channel metric.
    kg=gh[np.ix_(keep,keep)]
    nn=np.sqrt(np.maximum(np.diag(kg),0))
    kg=.5*kg+.5*np.outer(nn,nn)
    # Include bias structure, including the explicit constant channel.
    kg=block_diag(kg,0.)
    base=np.r_[positive_bias[keep],1.]
    kg+=np.outer(base,base)
    ev,vec=np.linalg.eigh(kg)
    fac=vec*np.sqrt(np.maximum(ev,0))
    sm=gaussian_filter(v5[active],(0,0,.5,.5))
    path=np.einsum('oihw,ij->ojhw',sm,fac,optimize=True).reshape(len(active),-1)
    raw=v5[active].reshape(len(active),-1)
    path*=np.linalg.norm(raw)/max(np.linalg.norm(path),1e-15)
    x5=np.c_[.8*path,.6*raw,b5[active]]
    imp5=np.sum(mt[:,active]**2,axis=0)
    t5,r5,cl5,e5=coalesce(x5,imp5,kz,maxsize=8)
    full_r5=np.zeros((256,kz));full_r5[active]=r5
    z5=combine_out(t5,v5[active]);zb=t5@b5[active]
    ch=mt@ph;cz=mt@full_r5

    # Match nonlinear residual outputs to skip channels using only outgoing weights.
    dots=cz.T@ch
    zsq=np.sum(cz*cz,axis=0)
    alpha=np.clip(dots/np.maximum(zsq[:,None],1e-15),.08,12.)
    improvement=2*alpha*dots-alpha*alpha*zsq[:,None]
    zi,hj=linear_sum_assignment(-improvement)
    assert np.array_equal(zi,np.arange(kz))
    remaining=np.setdiff1d(np.arange(128),hj)
    order=np.r_[hj,remaining]
    scales=alpha[np.arange(kz),hj]
    nw3=nw3[order];nb3=nb3[order];nw4=nw4[order];nb4=nb4[order]
    z5=z5[:,order]/scales[:,None,None,None]
    zb=zb/scales
    ch=ch[:,order];cz=cz*scales
    delta=ch.copy();delta[:,:kz]-=cz
    u,s,vh=np.linalg.svd(delta,full_matrices=False)
    left=u[:,:linear]*np.sqrt(s[:linear])
    right=np.sqrt(s[:linear,None])*vh[:linear]

    net.update(c3_W=nw3,c3_b=nb3,c4_W=nw4,c4_b=nb4)
    n5=np.zeros((128,128,3,3));n5[:kz]=z5
    n5b=np.zeros(128);n5b[:kz]=zb
    lc=right.copy()
    lc[np.arange(linear),np.arange(kz,128)]-=1.
    n5[kz:,:,1,1]=lc

    # Domain-wide interval upper bounds; these do not evaluate a chosen input.
    upper1=np.maximum(0,net['c1_b']+10*np.abs(net['c1_W']).sum((1,2,3)))
    upper2=np.maximum(0,net['c2_b']+np.einsum('oihw,i->o',np.maximum(net['c2_W'],0),upper1))
    upper3=np.maximum(0,nb3+np.einsum('oihw,i->o',np.maximum(nw3,0),upper2))
    upper4=np.maximum(0,nb4+np.maximum(nw4,0).sum((1,2,3))*upper3)
    const=1.+np.maximum(-lc,0)@upper4
    n5b[kz:]=const
    coeff=np.linalg.solve(mf,np.c_[cz,left])
    net.update(c5_W=n5,c5_b=n5b,att_v=coeff[-1],
               fc_W=coeff[:-1],fc_b=fb-coeff[:-1,kz:]@const,
               head_W=head,head_b=hb)
    np.savez(out,**{k:np.asarray(v,dtype=np.float64) for k,v in net.items()})
    print('H retained A/B:',sum(keep<128),sum(keep>=128),'folded:',folded)
    print('H retained-score fractions:',score[keep[keep<128]].sum()/score[:128].sum(),
          score[keep[keep>=128]].sum()/score[128:].sum())
    print('Nonlinear C5 active A/B:',sum(active<128),sum(active>=128),'compressed to',kz)
    print('C5 weighted tensor error',e5)
    print('C5 cross-source clusters',sum(any(active[i]<128 for i in c) and any(active[i]>=128 for i in c) for c in cl5))
    print('Skip correction singular values',np.round(s[:25],4))
    print('Skip weighted relative error',np.linalg.norm(delta-left@right)/np.linalg.norm(ch))
    print('Affine bias range',const.min(),const.max(),'H upper-bound max',upper4.max())
    print('All arrays finite',all(np.isfinite(v).all() for v in net.values()),'numbers',sum(v.size for v in net.values()))
    np.savez('/work/design_details.npz',ph=ph,keep=keep,score=score,active=active,
             R5=full_r5,T5=t5,order=order,scales=scales,
             delta=delta,left=left,right=right,upper4=upper4,constant=const,
             fc_keep_A=fas[0][4],fc_keep_B=fas[1][4])
    return net
'''
p=Path('/work/merge_weights.py')
p.write_text(p.read_text()+code)
exec(p.read_text())
build_residual()

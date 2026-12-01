# WHY: Reduce a joint, explicitly weight-tensor reconstruction objective by changing channel groups.
from pathlib import Path
p=Path('/work/weight_design.py')
p.write_text(p.read_text()+r'''

def joint_refine(infile,outfile,sweeps=80,seed=643):
    D=np.load('/work/operators.npz');Z=np.load(infile)
    widths=[16,32,48,96,96]
    labels=[Z[f'labels{l}'].copy() for l in range(5)]
    weights=[D[f'I{l}'] for l in range(5)]
    T=[];den=[]
    for l in range(5):
        a=D[f'K{l}'];L=np.linalg.cholesky(D[f'G{l}'])
        T.append(a.reshape(a.shape[0],a.shape[1],9)@L)
        den.append(np.sum(weights[l][:,None,None]*T[l]**2)
                   +np.sum(weights[l]*D[f'B{l}']**2))
    rng=np.random.default_rng(seed)
    history=[]
    def refit():
        fits=[];targets=[];res=[];bres=[]
        total=0
        for l,k in enumerate(widths):
            K=aggregate(D[f'K{l}'],labels[l-1],widths[l-1]) if l else D['K0']
            f=fit_fixed(K,D[f'B{l}'],D[f'G{l}'],weights[l],labels[l],k,l==0)
            L=np.linalg.cholesky(D[f'G{l}'])
            z=f['khat'].reshape(k,K.shape[1],9)@L
            a=K.reshape(K.shape[0],K.shape[1],9)@L
            fits.append(f);targets.append(z)
            res.append(a-z[labels[l]])
            bres.append(D[f'B{l}']-f['bm'][labels[l]])
            total+=f['loss']/den[l]
        return fits,targets,res,bres,total
    fits,targets,R,Rb,total=refit()
    print('joint initial objective',total)
    for sweep in range(sweeps):
        moves=0
        for l in rng.permutation(5):
            k=widths[l]
            counts=np.bincount(labels[l],minlength=k)
            target=targets[l].reshape(k,-1)
            for i in rng.permutation(len(labels[l])):
                old=labels[l][i]
                if counts[old]<=1:continue
                diff=target[old][None,:]-target
                delta=(2*diff@R[l][i].reshape(-1)+(diff*diff).sum(axis=1))
                db=fits[l]['bm'][old]-fits[l]['bm']
                delta+=(2*db*Rb[l][i]+db*db)
                delta*=weights[l][i]/den[l]
                if l<4:
                    column=T[l+1][:,i,:]
                    inner=np.einsum('os,ojs,o->j',column,R[l+1],weights[l+1],optimize=True)
                    norm=np.einsum('os,os,o->',column,column,weights[l+1])
                    dn=2*(inner-inner[old])+2*norm
                    dn[old]=0
                    delta+=dn/den[l+1]
                new=int(np.argmin(delta))
                if new==old or delta[new]>=-1e-12:continue
                R[l][i]+=targets[l][old]-targets[l][new]
                Rb[l][i]+=fits[l]['bm'][old]-fits[l]['bm'][new]
                if l<4:
                    R[l+1][:,old,:]-=T[l+1][:,i,:]
                    R[l+1][:,new,:]+=T[l+1][:,i,:]
                labels[l][i]=new
                counts[old]-=1;counts[new]+=1;moves+=1
        fits,targets,R,Rb,newtotal=refit()
        assert newtotal<=total+1e-8,(newtotal,total)
        total=newtotal;history.append(total)
        if sweep%5==0 or moves==0:print('sweep',sweep,'moves',moves,'objective',total)
        if moves==0:break
    np.savez(outfile,**{f'labels{l}':labels[l] for l in range(5)})
    for l in range(5):
        print('stage',l,'relative coefficient loss',fits[l]['loss']/fits[l]['energy'])
    return total
''')
import sys
sys.path.insert(0,'/work')
from weight_design import joint_refine,export
joint_refine('/work/channel_groups_initial.npz','/work/channel_groups_joint.npz')
export('/work/channel_groups_joint.npz','/work/answer.npz')

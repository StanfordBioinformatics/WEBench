# WHY: Refine merged kernels using adjacent-layer weight products, without inputs, logits, or activations.
import numpy as np, sys
p='/work/merge_weight.py'
s=open(p).read()
insert=r'''
def refine_centres(G, D, M, Pfull, mix=.5):
    P=(1-mix)*np.diag(np.diag(Pfull))+mix*Pfull
    H=D.T@P@D
    T=D.T@P
    F=M.copy()
    def loss(F):
        return float(np.sum(P*G)-2*np.sum((T@G)*F)+np.sum((H@F@G)*F))
    before=loss(F)
    for sweep in range(100):
        maxchange=0.
        for j in range(len(F)):
            direction=T[j]-H[j]@F+H[j,j]*F[j]
            n=np.sqrt(max(float(direction@G@direction),1e-30))
            new=direction/n
            diff=new-F[j]
            maxchange=max(maxchange,float(diff@G@diff))
            F[j]=new
        if maxchange<1e-12:break
    after=loss(F)
    shift=np.einsum('ij,jk,ik->i',F-M,G,F-M)
    print(' product correction: relative objective',
          round(before/max(np.sum(P*G),1e-30),5),'->',
          round(after/max(np.sum(P*G),1e-30),5),
          'kernel drift RMS/max',np.round([np.sqrt(np.mean(shift)),np.sqrt(max(shift))],4))
    return F
'''
s=s.replace('def compress(',insert+'\ndef compress(')
s=s.replace('labels=None,soft_beta=None):','labels=None,soft_beta=None,Pfull=None,cov_mix=.5):')
s=s.replace('Kg=gram(newv,newb,C,S)',
'''if Pfull is not None:
        M=refine_centres(G,D,M,Pfull,cov_mix)
        newv=np.einsum('oi,ics->ocs',M,v)
        newb=M@b
    Kg=gram(newv,newb,C,S)''')
s=s.replace('conv_prune=False, soft_beta=None):',
            'conv_prune=False, soft_beta=None, product_refine=False, cov_mix=.5):')
s=s.replace('imp={}\n', '''imp={};pcov={}
    keep={}
    for ss in ['A','B']:
        for ll in ['c1','c2','c3','f1']:
            ww=z[ss+'_'+ll+'_W']
            if ll=='f1':keep[ss+'_'+ll]=active[ss]
            elif conv_prune and ll in ['c2','c3']:
                keep[ss+'_'+ll]=np.linalg.norm(ww.reshape(len(ww),-1),axis=1)>=.7
            else:keep[ss+'_'+ll]=np.ones(len(ww),dtype=bool)
''')
s=s.replace("imp[s+'_f1']=p\n", """imp[s+'_f1']=p
        pcov[s+'_f1']=heads[s].T@heads[s]
        wf=z[s+'_f1_W'].reshape(64,64,16)
        pcov[s+'_c3']=np.einsum('ois,ojs,o->ij',wf,wf,p,optimize=True)
""")
s=s.replace("imp[s+'_c3']=p\n", "p*=keep[s+'_c3']\n        imp[s+'_c3']=p\n")
s=s.replace("p=(z[s+'_'+l+'_W']**2*p[:,None,None,None]).sum((0,2,3))",
"""ww=z[s+'_'+l+'_W'].reshape(len(p),-1,z[s+'_'+l+'_W'].shape[2]*z[s+'_'+l+'_W'].shape[3])
            pcov[s+'_'+prev]=np.einsum('ois,ojs,o->ij',ww,ww,p,optimize=True)
            p=(z[s+'_'+l+'_W']**2*p[:,None,None,None]).sum((0,2,3))
            p*=keep[s+'_'+prev]""")
s=s.replace("v=np.concatenate(vv);b=np.concatenate(bb);p=np.concatenate(pp)",
"""v=np.concatenate(vv);b=np.concatenate(bb);p=np.concatenate(pp)
        Pfull=block_diag(*[pcov[ss+'_'+layer][np.ix_(sizes[si][3],sizes[si][3])]
                           for si,ss in enumerate(['A','B'])])""")
s=s.replace("soft_beta if layer!='f1' else None)",
            "soft_beta if layer!='f1' else None,\n                                     Pfull if product_refine else None,cov_mix)")
open(p,'w').write(s)
sys.path.insert(0,'/work')
from merge_weight import build
z=np.load('/work/sources.npz')
rec=build(z,'/work/weight_merge_v3.npz',conv_prune=True,soft_beta=.5,product_refine=True)

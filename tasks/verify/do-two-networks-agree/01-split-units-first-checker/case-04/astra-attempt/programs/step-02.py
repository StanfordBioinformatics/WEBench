# WHY: Construct and test a certificate using symbolic affine expressions and whole-box interval bounds.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

def construct(W, verbose=True):
    D = 17+3*512
    lower=np.zeros(D); upper=np.zeros(D)
    lower[0]=upper[0]=1
    lower[1:17]=-1; upper[1:17]=1
    kinds={n:np.zeros((3,256)) for n in ['A','B']}
    groups={n:np.zeros((3,256)) for n in ['A','B']}
    scales={n:np.ones((3,256)) for n in ['A','B']}
    prev={}
    pres={}
    outs={}
    reps_all={}
    for l in range(1,4):
        active=17+512*(l-1)
        pre={}
        for n in ['A','B']:
            if l==1:
                p=np.zeros((256,D))
                p[:,0]=W[n+'_b1']
                p[:,1:17]=W[n+'_W1']
            else:
                p=W[f'{n}_W{l}']@prev[n]
                p[:,0]+=W[f'{n}_b{l}']
            pre[n]=p
            pres[f'{n}{l}']=p
        reps=[]
        repmax=[]
        lookup={}
        for n in ['A','B']:
            out=np.zeros((256,D))
            for i,p in enumerate(pre[n]):
                v=p[:active]
                lo=np.maximum(v,0)@lower[:active]+np.minimum(v,0)@upper[:active]
                hi=np.maximum(v,0)@upper[:active]+np.minimum(v,0)@lower[:active]
                if hi <= 0:
                    kinds[n][l-1,i]=0
                elif lo >= 0:
                    kinds[n][l-1,i]=1
                    out[i]=p
                else:
                    kinds[n][l-1,i]=2
                    m=np.max(np.abs(v))
                    norm=v/m
                    key=np.round(norm,11).tobytes()
                    k=lookup.get(key,None)
                    if k is None and reps:
                        errs=np.max(np.abs(np.asarray(reps)/np.asarray(repmax)[:,None]-norm),axis=1)
                        j=int(np.argmin(errs))
                        if errs[j] < 1e-12:
                            k=j
                    if k is None:
                        k=len(reps)
                        s=2.**np.floor(np.log2(m))
                        e=v/s
                        reps.append(e.copy())
                        repmax.append(np.max(np.abs(e)))
                        eu=np.maximum(e,0)@upper[:active]+np.minimum(e,0)@lower[:active]
                        upper[active+k]=max(0.,eu)
                    else:
                        s=m/repmax[k]
                        e=reps[k]
                        assert np.max(np.abs(v/s-e)) <= 1e-11*(1+repmax[k])
                    lookup[key]=k
                    groups[n][l-1,i]=k
                    scales[n][l-1,i]=s
                    out[i,active+k]=s
            prev[n]=out
            outs[f'{n}{l}']=out
        reps_all[l]=np.asarray(reps)
        if verbose:
            print('Layer',l,'groups',len(reps))
            for n in ['A','B']:
                print(n, 'kind counts',np.bincount(kinds[n][l-1].astype(int),minlength=3),
                      'scale range',scales[n][l-1].min(),scales[n][l-1].max())
            ga=set(groups['A'][l-1,kinds['A'][l-1]==2].astype(int))
            gb=set(groups['B'][l-1,kinds['B'][l-1]==2].astype(int))
            print('shared / A-only / B-only groups:',len(ga&gb),len(ga-gb),len(gb-ga))
    output={}
    for n in ['A','B']:
        output[n]=(W[n+'_W4']@prev[n])[0]
        output[n][0]+=W[n+'_b4'][0]
    delta=output['A']-output['B']
    tol=1e-9*(1+np.max(np.abs(output['A'])))
    if verbose:
        nz=np.flatnonzero(np.abs(delta)>tol)
        print('Output comparison max error',np.max(np.abs(delta)), 'tolerance',tol)
        print('Nonmatching coefficients:',[(int(j),float(delta[j])) for j in nz[:40]])
    result={'verdict':np.array([1.]), 'x':np.zeros(16)}
    for n in ['A','B']:
        result[n.lower()+'_kind']=kinds[n]
        result[n.lower()+'_group']=groups[n]
        result[n.lower()+'_scale']=scales[n]
    state=dict(lower=lower,upper=upper,delta=delta,output_A=output['A'],output_B=output['B'])
    state.update({'pre_'+k:v for k,v in pres.items()})
    state.update({'out_'+k:v for k,v in outs.items()})
    state.update({f'reps{l}':v for l,v in reps_all.items()})
    return result,state

if __name__=='__main__':
    W=np.load('/work/weights.npz')
    result,state=construct(W)
    np.savez('/work/certificate_candidate.npz',**result)
    np.savez('/work/symbolic.npz',**state)
'''
Path('/work/construct.py').write_text(code)
exec(compile(code,'/work/construct.py','exec'))

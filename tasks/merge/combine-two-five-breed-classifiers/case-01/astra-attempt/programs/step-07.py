# WHY: Form linear weight-operator products (no input vectors), then solve bounded, regularized weight-tensor corrections.
from pathlib import Path
Path('/work/weight_products.py').write_text(r'''
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve

Z=np.load('/work/sources.npz')
def conv_pool_matrix(w,side,dilation=1):
    outc,inc,kh,kw=w.shape
    half=side//2
    rr=[];cc=[];vv=[]
    # This constructs a sparse weight matrix with uniform pooling coefficients.
    # It is never multiplied by an input image or any concrete input vector.
    orow,ocol=np.meshgrid(np.arange(half),np.arange(half),indexing='ij')
    outpos=(orow*half+ocol).ravel()
    for kr in range(kh):
        for kc in range(kw):
            for pr in range(2):
                for pc in range(2):
                    ir=(2*orow+pr+dilation*(kr-kh//2)).ravel()
                    ic=(2*ocol+pc+dilation*(kc-kw//2)).ravel()
                    ok=(ir>=0)&(ir<side)&(ic>=0)&(ic<side)
                    ip=ir[ok]*side+ic[ok]
                    op=outpos[ok]
                    r=(np.arange(outc)[:,None,None]*half**2+op[None,None,:])
                    c=(np.arange(inc)[None,:,None]*side**2+ip[None,None,:])
                    shape=(outc,inc,len(op))
                    rr.append(np.broadcast_to(r,shape).ravel())
                    cc.append(np.broadcast_to(c,shape).ravel())
                    vv.append(np.broadcast_to(w[:,:,kr,kc,None]/4,shape).ravel())
    mat=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),
                         shape=(outc*half**2,inc*side**2))
    return mat.tocsr()

def convolution_product(d):
    mats=[conv_pool_matrix(d['c1_W'],32),conv_pool_matrix(d['c2_W'],16),
          conv_pool_matrix(d['c3_W'],8,2)]
    j=mats[-1]
    j=j@mats[1]
    j=j@mats[0]
    return j.toarray()

def targets():
    norms=np.concatenate([np.linalg.norm(Z[s+'_f1_W'],axis=1) for s in ['A','B']])
    keep=np.sort(np.argsort(norms)[-64:])
    picks=[keep[keep<64],keep[keep>=64]-64]
    ts=[]
    for s,p in zip(['A','B'],picks):
        d={l+'_W':Z[s+'_'+l+'_W'].copy() for l in ['c1','c2','c3','f1','f2']}
        p2=np.flatnonzero(np.linalg.norm(d['c2_W'].reshape(32,-1),axis=1)>=.7)
        p3=np.flatnonzero(np.linalg.norm(d['c3_W'].reshape(64,-1),axis=1)>=.7)
        d['c2_W']=d['c2_W'][p2]
        d['c3_W']=d['c3_W'][p3][:,p2]
        f=d['f1_W'][p].reshape(len(p),64,16)[:,p3].reshape(len(p),-1)
        j=convolution_product(d)
        ts.append(f@j)
    return np.concatenate(ts)

def correct(name,target,strength=1.,max_relative_change=.2):
    d=dict(np.load('/work/'+name+'.npz'))
    j=convolution_product(d)
    f=d['f1_W']
    residual=target-f@j
    h=j@j.T
    ridge=strength*np.trace(h)/len(h)
    delta=cho_solve(cho_factor(h+ridge*np.eye(len(h))),j@residual.T).T
    relative=np.linalg.norm(delta)/np.linalg.norm(f)
    factor=min(1.,max_relative_change/max(relative,1e-15))
    delta*=factor
    before=np.linalg.norm(residual)/np.linalg.norm(target)
    after=np.linalg.norm(target-(f+delta)@j)/np.linalg.norm(target)
    print(name,'weight-product relative error',round(float(before),4),'->',round(float(after),4),
          'f1 relative change',round(float(np.linalg.norm(delta)/np.linalg.norm(f)),4),
          'regularization',round(float(ridge),7))
    d['f1_W']=f+delta
    np.savez('/work/'+name+'_product.npz',**d)
    return before,after

if __name__=='__main__':
    target=targets()
    np.save('/work/product_target.npy',target)
    for name in ['merge_smooth','merge_raw','merge_diag','merge_sparse','merge_centered','merge_diag_sparse']:
        correct(name,target)
''')
exec(compile(Path('/work/weight_products.py').read_text(),'/work/weight_products.py','exec'))

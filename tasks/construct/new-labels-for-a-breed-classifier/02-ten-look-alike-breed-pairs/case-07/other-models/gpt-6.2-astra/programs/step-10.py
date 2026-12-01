# WHY: Compare the global bend decomposition with a pair-local affine-normal geometry built only from outgoing and incoming weights.
import sys,numpy as np
sys.path.insert(0,'/work')
src=open('/work/bend.py').read()
src=src.replace('base_metric=None, verbose=False','base_metric=None, local=0., localspread=0., verbose=False')
src=src.replace('offset=a+A@u\n    p0=ndtr(offset/', 'offset0=a+A@u\n    p0=ndtr(offset0/')
src=src.replace('BB=B+(np.sqrt(1+focus)-1)*np.outer(B@vhat,vhat)', '''normals=((F[[i,k]]-F.mean(0))*p0)@B
        normals/=np.linalg.norm(normals,axis=1,keepdims=True)
        mid=normals.mean(0)
        sep=(normals[0]-normals[1])*.5
        # Add affine offsets in proportion to each incoming normal's
        # alignment with the equal-member bisector. The equal-member
        # separation gives a second rank-one orientation emphasis.
        offset=offset0+local*(B@mid)
        BB=B+(np.sqrt(1+focus)-1)*np.outer(B@vhat,vhat)
        es=np.linalg.norm(sep)
        BB=BB+(np.sqrt(1+localspread**2*es**2)-1)*np.outer(BB@sep,sep)/max(1e-10,es**2)''')
open('/work/merge.py','w').write(src)
import merge as k
w0,b0=k.construct(W,focus=.5)
F=W['fc2_w']; M=F[k.pairs].mean(1)
diff=lambda w:(w-M)-(w-M).mean(0)
X=diff(w0)
np.set_printoptions(precision=2,suppress=True,linewidth=150)
for l,sp in [(0,1.3),(.9,0),(.9,1.3),(1.6,1.6)]:
    w,b=k.construct(W,local=l,localspread=sp)
    Y=diff(w)
    print('local, spread',l,sp,'cos of centered updates', (X*Y).sum(1)/np.linalg.norm(X,axis=1)/np.linalg.norm(Y,axis=1))
    print('update norm ratio', np.linalg.norm(Y,axis=1)/np.linalg.norm(X,axis=1))
    print('bias difference from contrast-focused version', b-b0)

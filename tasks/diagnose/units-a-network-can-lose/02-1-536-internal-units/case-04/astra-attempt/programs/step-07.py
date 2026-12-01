# WHY: Enumerate affine activation regions along full box-spanning segments.
# This computes symbolic affine forms and hyperplane intersections, not pointwise network activations or outputs.
import numpy as np,pickle
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz")
A=D["W1"]; R=np.c_[A,D["b1"]]; V=D["W2"]
P=Q["canon"]; group=Q["group"]; scale=Q["scale"]
lo=D["lo"]; hi=D["hi"]; width=hi-lo
dead=np.array([12,215,320,337,481,731])
cells=[]; witnesses={}; lines=[]; covered=np.zeros(768,bool)
for line_id in range(24):
    if line_id<16:
        idx=line_id*31 % 768
    else:
        missing=np.flatnonzero(~covered)
        if not len(missing):break
        idx=int(missing[0])
    sg=np.where(A[idx]>=0,1.,-1.)
    # Slightly inset endpoints avoid incidental coincidences with box vertices.
    e1=(np.arange(12)+1)/4096
    e2=(np.arange(12)[::-1]+3)/4096
    v=np.where(sg>0,lo+width*e1,hi-width*e1)
    u=np.where(sg>0,hi-width*e2,lo+width*e2)
    d=u-v
    pa=P[:,:12]@d
    pb=P[:,:12]@v+P[:,-1]
    if np.any((pa==0)&(pb==0)):
        print("skipped degenerate line",line_id);continue
    roots=np.full(len(P),np.inf)
    np.divide(-pb,pa,out=roots,where=pa!=0)
    ev=sorted([(float(t),g) for g,t in enumerate(roots) if 0<t<1])
    cs=(pb>0)|((pb==0)&(pa>0))
    mask=cs[group] == (scale>0)
    M=V[:,mask]@R[mask];M[:,-1]+=D["b2"]
    left=0.; events=ev+[(1.,-1)]
    lid=len(lines); lines.append((v,u,int(idx)))
    for right,g in events:
        if right-left>1e-8:
            a=M[:,:12]@d
            b=M[:,:12]@v+M[:,-1]
            rt=np.full(768,np.inf)
            np.divide(-b,a,out=rt,where=a!=0)
            cross=np.flatnonzero((rt>left+1e-9)&(rt<right-1e-9))
            if len(cross):
                ci=len(cells)
                cells.append((lid,left,right,mask.copy(),cross.copy()))
                covered|=mask
                for j in cross:
                    if int(j) not in witnesses:
                        witnesses[int(j)]=(ci,float(rt[j]),M[j].copy())
        if g>=0:
            inds=np.flatnonzero(group==g)
            changes=np.where(mask[inds],-1.,1.)
            M+=(V[:,inds]*changes)@R[inds]
            mask[inds]=~mask[inds]
        left=right
    print("line",lid,"cells total",len(cells),"second kink witnesses",len(witnesses),
          "first active coverage",int(covered.sum()))
print("second rows without kink witness",sorted(set(range(768))-set(witnesses)))
print("first without active coverage",np.flatnonzero(~covered).tolist())
with open("/work/geometry.pkl","wb") as f:
    pickle.dump(dict(cells=cells,witnesses=witnesses,lines=lines,covered=covered),f)

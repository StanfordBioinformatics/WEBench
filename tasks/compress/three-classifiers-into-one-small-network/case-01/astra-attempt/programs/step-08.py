# WHY: Construct a kernel-rescaled variant and improve channel expansion by least squares between filter coefficients only.
from pathlib import Path
import subprocess,sys,os
s=Path("/work/weight_compress.py").read_text()
insert=r'''
def resize_coefficients(w,src,dst):
    source=src.copy()
    for axis in range(2):
        old=max(float(np.max(np.abs(src[:,axis]))),1e-12)
        new=float(np.max(np.abs(dst[:,axis])))
        source[:,axis]*=new/old
    p=np.ones((len(dst),len(src)))
    for axis in range(2):
        if np.max(np.abs(dst[:,axis]))>0:
            p*=np.maximum(1-np.abs(dst[:,None,axis]-source[None,:,axis]),0)
    p/=p.sum(0,keepdims=True)
    return np.einsum("ncs,ts->nct",w.reshape(len(w),w.shape[1],-1),p,optimize=True)
'''
s=s.replace('def kmeans(x,weights,k,seed,restarts=16):',insert+'\ndef kmeans(x,weights,k,seed,restarts=16):')
old='''    approx=expansion@features(neww,uin,R,xy,ell)
    old=features(w,uin,R,xy,ell)'''
new=r'''    # Convex two-anchor coefficient projection. Unit mass preserves the
    # parameter-derived cancellation direction exactly.
    center_parameters=newb+np.einsum("ncs,s,c->n",neww,coverage,offset_in)
    cx=np.column_stack([znew/newu[:,None],center_parameters/newu])
    cn=np.maximum(np.linalg.norm(cx,axis=1),1e-20)
    paircos=(cx@cx.T)/cn[:,None]/cn[None,:]
    expansions=np.zeros_like(expansion)
    split_count=0
    for row in range(n):
        distances=np.sum((cx-x[row])**2,axis=1)
        near=np.argsort(distances)[:min(8,k)]
        bestloss=float(distances[near[0]])
        best=[(int(near[0]),1.)]
        for aa in range(len(near)):
            for bb in range(aa+1,len(near)):
                a=int(near[aa]); bidx=int(near[bb])
                if paircos[a,bidx]<.5:
                    continue
                delta=cx[a]-cx[bidx]
                t=float(np.clip((x[row]-cx[bidx])@delta/max(delta@delta,1e-20),0.,1.))
                err=x[row]-(t*cx[a]+(1-t)*cx[bidx])
                loss=float(err@err)
                if loss<bestloss-1e-12:
                    bestloss=loss
                    best=[(a,t),(bidx,1-t)]
        if len(best)==2 and min(v for _,v in best)>1e-8:
            split_count+=1
        for c,co in best:
            expansions[row,c]+=uo[row]*co/newu[c]
    expansion=expansions
    assert np.allclose(expansion@newu,uo,rtol=1e-12,atol=1e-12)
    print(name,"two-anchor coefficient representations:",split_count,"/",n,flush=True)
    approx=expansion@features(neww,uin,R,xy,ell)
    old=features(w,uin,R,xy,ell)'''
assert old in s
s=s.replace(old,new)
s=s.replace('wp2=project(w2,coords(5,3),coords(3,3),ell2)',
            'wp2=resize_coefficients(w2,coords(5,3),coords(3,3))\n    ell2out=.75*ell2')
s=s.replace('c2,b2s,u2s,r2,m2=merge("c2",wp2,b2,u2,imp2,u1s,r1,coords(3,3),ell2,32,seed+1,',
            'c2,b2s,u2s,r2,m2=merge("c2",wp2,b2,u2,imp2,u1s,r1,coords(3,3),ell2out,32,seed+1,')
s=s.replace('wp3=project(w3,coords(3,3,2),coords(3,3),ell3)',
            'wp3=w3.copy()\n    ell3out=.5*ell3')
s=s.replace('c3,b3s,u3s,r3,m3=merge("c3",wp3,b3,u3,imp3,u2s,r2,coords(3,3),ell3,48,seed+2,',
            'c3,b3s,u3s,r3,m3=merge("c3",wp3,b3,u3,imp3,u2s,r2,coords(3,3),ell3out,48,seed+2,')
s=s.replace('projected=project(mapped,coords(9,9),dest,1.5)/cover[None,None,:]',
            'projected=resize_coefficients(mapped,coords(9,9),dest)/cover[None,None,:]')
Path("/work/weight_compress_rescaled.py").write_text(s)
driver=r'''
import sys,json
sys.path.insert(0,"/work")
import weight_compress_rescaled as C
reports={}
for members,name in [([0,1,2],"joint"),([0],"member0"),([1],"member1"),([2],"member2")]:
    print("\nBUILD",name,flush=True)
    reports[name]=C.build(members,f"/work/{name}_rescaled.npz")
with open("/work/rescaled_reports.json","w") as f:
    json.dump(reports,f,indent=2)
print("\nCOEFFICIENT-ERROR SUMMARY")
for name,r in reports.items():
    errs=[r[f"c{i}"]["relative_weight_error"] for i in range(1,5)]
    print(name,errs,"sum squared",sum(e*e for e in errs),flush=True)
'''
Path("/work/build_rescaled.py").write_text(driver)
r=subprocess.run([sys.executable,"/work/build_rescaled.py"],text=True,capture_output=True,
                 env={**os.environ,"OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"2"},timeout=900)
print(r.stdout)
print(r.stderr)
if r.returncode:
    raise RuntimeError(r.returncode)

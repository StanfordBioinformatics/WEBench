# WHY: Refine weight-only normalization and build four algebraic candidates; no network is evaluated.
from pathlib import Path
import subprocess, sys, os
p=Path("/work/weight_compress.py")
s=p.read_text()
s=s.replace('CM = np.load("/work/coefficient_metric.npz")',
            'CM = np.load("/work/coefficient_metric.npz")\nREF = np.load("/work/coefficient_references.npz")')
old='''    e6=energy(w6.reshape(128,128,7),u5,np.eye(128),xy6,1.5)
    s=np.sqrt(np.maximum(e6,1e-16))
    u6=np.mean(u5)*s/np.exp(np.mean(np.log(s)))
    u6=np.clip(u6,.5*np.mean(u5),2*np.mean(u5))'''
new='''    e6=REF[f"m{j}_e6"].copy()
    u6=REF[f"m{j}_u6"].copy()'''
assert old in s
s=s.replace(old,new)
old='''    late_parts=[late(j) for j in members]
    out={}'''
new='''    late_parts=[late(j) for j in members]
    sal3=[]; sal2=[]; sal1=[]
    for j,lp in zip(members,late_parts):
        class_kernel=np.einsum("ko,oihw->kihw",lp[4],lp[0],optimize=True)
        a3=np.sum(class_kernel**2,axis=(0,2,3))
        a3=np.maximum(a3,.05*np.mean(a3))
        a2=np.einsum("o,oihw->i",a3,D[f"m{j}_conv3_w"]**2)
        a1=np.einsum("o,oihw->i",a2,D[f"m{j}_conv2_w"]**2)
        sal3.append(a3); sal2.append(a2); sal1.append(a1)
    out={}'''
assert old in s
s=s.replace(old,new)
s=s.replace('imp1=np.concatenate([np.sum(D[f"m{j}_conv2_w"]**2,axis=(0,2,3)) for j in members])',
            'imp1=np.concatenate(sal1)')
s=s.replace('imp2=np.concatenate([np.sum(D[f"m{j}_conv3_w"]**2,axis=(0,2,3)) for j in members])',
            'imp2=np.concatenate(sal2)')
old='''    imp3=np.concatenate([np.einsum("o,ochw->c",np.sum(lp[4]**2,axis=0),lp[0]**2)
                         for lp in late_parts])'''
assert old in s
s=s.replace(old,'    imp3=np.concatenate(sal3)')
p.write_text(s)
driver=r'''
import sys, json
sys.path.insert(0,"/work")
import weight_compress as C
reports={}
for members,name in [([0,1,2],"joint"),([0],"member0"),([1],"member1"),([2],"member2")]:
    print("\nBUILD",name,flush=True)
    reports[name]=C.build(members,f"/work/{name}.npz")
with open("/work/compression_reports.json","w") as f:
    json.dump(reports,f,indent=2)
print("\nCOEFFICIENT-ERROR SUMMARY")
for name,r in reports.items():
    errs=[r[f"c{i}"]["relative_weight_error"] for i in range(1,5)]
    print(name,errs,"sum squared",sum(e*e for e in errs),flush=True)
'''
Path("/work/build_alternatives.py").write_text(driver)
r=subprocess.run([sys.executable,"/work/build_alternatives.py"],text=True,capture_output=True,
                 env={**os.environ,"OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"2"},timeout=900)
print(r.stdout)
print(r.stderr)
if r.returncode:
    raise RuntimeError(r.returncode)

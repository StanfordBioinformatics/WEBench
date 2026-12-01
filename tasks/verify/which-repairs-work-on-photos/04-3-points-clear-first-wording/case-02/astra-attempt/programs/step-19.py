# WHY: Rerun the within-group weight-kernel analysis after copying the read-only convolution array.
from pathlib import Path
p=Path("/work/_block.py")
# Preserve the preceding analysis code, replacing only its attempted in-place normalization.
s=p.read_text()
old='C6=W["conv6_w"].reshape(128,-1);C6/=np.linalg.norm(C6,axis=1,keepdims=True)'
new='C6=W["conv6_w"].reshape(128,-1).copy();C6/=np.linalg.norm(C6,axis=1,keepdims=True)'
if old not in s:
    print("The preceding block is not available at this path; no analysis was run.")
else:
    s=s.replace(old,new)
    Path("/work/group_geometry.py").write_text(s)
    exec(compile(s,"/work/group_geometry.py","exec"))

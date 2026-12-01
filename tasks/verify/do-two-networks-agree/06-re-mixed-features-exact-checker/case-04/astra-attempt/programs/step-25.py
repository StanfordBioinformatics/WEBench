# WHY: Refine the activation-region MILP using structural paired gates only, then compute domain-wide LP bounds.
from pathlib import Path
p=Path('/work/region_milp.py')
s=p.read_text()
s=s.replace("caps=np.array([k for k,e in enumerate(E2) if not np.any(e[1:17]) and np.all(e[17:]<=0)],int)",
            "caps=np.array(sorted({k for pair in P[2] for k in pair}),int)\nassert all(not np.any(E2[k,1:17]) and np.all(E2[k,17:]<=0) for k in caps)")
p.write_text(s)
exec(compile(s,str(p),'exec'))

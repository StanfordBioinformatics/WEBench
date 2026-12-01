# WHY: Optimize the same exact activation-region MILP without a feasibility cutoff, allowing feasible solver witnesses and bounds.
from pathlib import Path
p=Path('/work/solve_region.py')
s=p.read_text()
s=s.replace("add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)",
"""if len(sys.argv)<4 or sys.argv[3]!='nocut':
    add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)""")
s=s.replace("start=time.time()\nres=milp", """with open('/work/region_milp_matrix.pkl','wb') as f:
    pickle.dump(dict(obj=obj,integ=np.array(integ),lbs=np.array(lbs),ubs=np.array(ubs),
                     mat=mat,rl=np.array(rl),ru=np.array(ru),dvars=dvars),f)
start=time.time()
res=milp""")
p.write_text(s)
import subprocess
r=subprocess.run(['python',str(p),'-1','240','nocut'],text=True,capture_output=True)
print(r.stdout[-16000:])
print(r.stderr[-2000:])

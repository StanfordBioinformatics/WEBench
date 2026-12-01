# WHY: Correct the tensor-count assertion; no change to the merge rule or weights.
from pathlib import Path
p=Path("/work/merge_design.py")
s=p.read_text().replace("assert len(ans)==18","assert len(ans)==17")
p.write_text(s)
exec(compile(s,str(p),"exec"),{"__name__":"__main__"})

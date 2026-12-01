# WHY: List available modules to find the MILP solver.
import pkg_resources
installed = [d.project_name for d in pkg_resources.working_set]
print([p for p in installed if 'mip' in p.lower() or 'pulp' in p.lower() or 'ortools' in p.lower() or 'scipy' in p.lower()])

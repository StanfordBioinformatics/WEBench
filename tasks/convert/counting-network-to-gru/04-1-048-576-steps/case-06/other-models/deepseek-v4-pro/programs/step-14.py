# WHY: Check if pulp is available
import sys
print('pulp' in sys.modules)
try:
    import pulp
    print('import successful')
except ImportError as e:
    print(e)

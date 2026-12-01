# WHY: Try to import execute
try:
    import execute
    print(execute.__file__)
except ImportError as e:
    print(e)

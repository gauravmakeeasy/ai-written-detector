import traceback
import sys

try:
    import train_export_logreg
    print('import succeeded')
except Exception:
    traceback.print_exc()
    sys.exit(1)

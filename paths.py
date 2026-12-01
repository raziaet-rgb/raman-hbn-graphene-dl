import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('RAMAN_DATA', os.path.join(ROOT_DIR, 'data')) + '/'
OUT_DIR = os.environ.get('RAMAN_OUT', os.path.join(ROOT_DIR, 'results')) + '/'

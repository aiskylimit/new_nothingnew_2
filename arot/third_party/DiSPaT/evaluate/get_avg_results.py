import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from evaluate.aggregate_dataset_results import main

if __name__ == '__main__':
    main()

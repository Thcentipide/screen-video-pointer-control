"""Start a training run: python train.py --name NAME --method intact_sadl

This file stays tiny on purpose. Windows re-imports the start script in every data worker,
and importing torch there would cost gigabytes of memory.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # or every worker reserves buffers for 12 threads

if __name__ == "__main__":
    from vac.train import main

    main()

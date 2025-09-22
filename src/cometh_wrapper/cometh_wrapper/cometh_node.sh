#!/bin/bash
# Activate the Python 3.7 virtual environment
source ~/collaborice_cometh_wrapper/.venv/bin/activate

# Execute the actual node inside the venv
exec python3 -m cometh_pkg.cometh_node "$@"
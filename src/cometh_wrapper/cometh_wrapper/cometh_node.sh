#!/bin/bash

# Activate the Python 3.7 venv
source ~/collaborice_cometh_wrapper/.venv/bin/activate

# Make Python aware of the external node
export PYTHONPATH=~/collaborice_cometh_wrapper:$PYTHONPATH

# Run the node inside venv
exec python3 -m cometh_pkg.cometh_node "$@"
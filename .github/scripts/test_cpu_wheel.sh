#!/usr/bin/env bash
# Each Python interpreter installs the same artifact from dist/.
set -euo pipefail

if [[ "$1" == latest ]]; then
  python -m pip install numpy
  package=torch
else
  python -m pip install 'numpy<2'
  package="torch==$1"
fi
if [[ "$RUNNER_OS" == macOS ]]; then
  python -m pip install "$package"
else
  python -m pip install "$package" --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install --no-deps dist/*.whl
python -c 'import fast_rnnt, torch; print(torch.__version__); assert not fast_rnnt.with_cuda()'
python -m unittest discover -s fast_rnnt/python/tests -p '*_test.py' -v

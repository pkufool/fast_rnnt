"""Embed the nvcc fat binary in a C++ translation unit."""

import sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
with Path(sys.argv[2]).open("w", encoding="ascii") as f:
    f.write("alignas(8) static const unsigned char kKernels[] = {\n")
    for offset in range(0, len(data), 32):
        f.write(",".join(map(str, data[offset : offset + 32])) + ",\n")
    f.write("};\n")

#!/usr/bin/env python3
#
# Copyright (c)  2022  Xiaomi Corporation (author: Wei Kang)

import os
import re
import shlex
import subprocess
from pathlib import Path
import sys

import setuptools
from setuptools.command.build_ext import build_ext

cur_dir = os.path.dirname(os.path.abspath(__file__))


class BuildExtension(build_ext):
    def build_extension(self, ext):
        build_dir = Path(self.build_temp).resolve()
        config = "Debug" if self.debug else "Release"
        args = [
            "cmake",
            "-S",
            cur_dir,
            "-B",
            str(build_dir),
            f"-DCMAKE_BUILD_TYPE={config}",
            "-DFT_BUILD_TESTS=OFF",
            f"-DPython3_EXECUTABLE={sys.executable}",
            *shlex.split(os.environ.get("FT_CMAKE_ARGS", "")),
        ]
        subprocess.check_call(args)
        cmd = [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            config,
            "--target",
            ext.name,
        ]
        make_args = shlex.split(os.environ.get("FT_MAKE_ARGS", ""))
        if make_args:
            cmd.extend(["--", *make_args])
        subprocess.check_call(cmd)

        dest = Path(self.get_ext_fullpath(ext.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Windows uses a plain .pyd suffix for the stable ABI.
        src = build_dir / "lib" / dest.name
        self.copy_file(str(src), str(dest))


def read_long_description():
    with open("README.md", encoding="utf8") as f:
        readme = f.read()
    return readme


def get_package_version():
    with open("CMakeLists.txt") as f:
        content = f.read()

    latest_version = re.search(r"set\(FT_VERSION (.*)\)", content).group(1)
    latest_version = latest_version.strip('"')
    return latest_version


def get_requirements():
    with open("requirements.txt", encoding="utf8") as f:
        requirements = f.read().splitlines()

    return requirements


package_name = "fast_rnnt"

setuptools.setup(
    name=package_name,
    version=get_package_version(),
    author="Dan Povey",
    author_email="dpovey@gmail.com",
    package_dir={"": "fast_rnnt/python"},
    py_modules=["_fast_rnnt"],
    python_requires=">=3.9",
    packages=[package_name],
    url="https://github.com/danpovey/fast_rnnt",
    description="Fast and memory-efficient RNN-T loss.",
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    install_requires=get_requirements(),
    ext_modules=[
        setuptools.Extension(
            "_fast_rnnt_native", sources=[], py_limited_api=True
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
    classifiers=[
        "Programming Language :: C++",
        "Programming Language :: Python",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    license="Apache licensed, as found in the LICENSE file",
)

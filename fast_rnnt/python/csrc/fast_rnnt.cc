// Copyright (c) 2022 Xiaomi Corporation
// SPDX-License-Identifier: Apache-2.0
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "fast_rnnt/csrc/mutual_information.h"
#include <exception>

namespace {

// The Python wrapper owns all tensors. In particular, no torch C++ objects
// or CPython implementation details cross this boundary.
bool DataPtr(PyObject *tensor, void **out) {
  if (tensor == Py_None) {
    *out = nullptr;
    return true;
  }
  PyObject *address = PyObject_CallMethod(tensor, "data_ptr", nullptr);
  if (!address)
    return false;
  *out = PyLong_AsVoidPtr(address);
  Py_DECREF(address);
  return !PyErr_Occurred();
}

PyObject *Run(PyObject *, PyObject *args) {
  fast_rnnt::Recursion a{};
  int use_double;
  PyObject *stream, *tensors[8];
  if (!PyArg_ParseTuple(args, "iiiipOOOOOOOOO:_run", &a.B, &a.S, &a.T, &a.T1,
                        &use_double, &stream, &tensors[0], &tensors[1],
                        &tensors[2], &tensors[3], &tensors[4], &tensors[5],
                        &tensors[6], &tensors[7]))
    return nullptr;

  if (a.B == 0)
    Py_RETURN_NONE;
  void *ptrs[8];
  for (int i = 0; i != 8; ++i)
    if (!DataPtr(tensors[i], &ptrs[i]))
      return nullptr;
  a.px = ptrs[0];
  a.py = ptrs[1];
  a.boundary = static_cast<const int64_t *>(ptrs[2]);
  a.p = ptrs[3];
  a.ans = ptrs[4];
  a.p_grad = ptrs[5];
  a.px_grad = ptrs[6];
  a.py_grad = ptrs[7];
  if (!a.p || !a.ans || (a.S && a.T1 && !a.px) || (a.T && !a.py) ||
      (tensors[2] != Py_None && !a.boundary) ||
      (tensors[5] != Py_None &&
       (!a.p_grad || (a.S && a.T1 && !a.px_grad) || (a.T && !a.py_grad)))) {
    PyErr_SetString(PyExc_ValueError,
                    "Expected tensors with allocated storage");
    return nullptr;
  }
  try {
    if (stream == Py_None) {
      fast_rnnt::RunCpu(a, use_double);
    } else {
#ifdef FT_WITH_CUDA
      auto handle = PyLong_AsVoidPtr(stream);
      if (PyErr_Occurred())
        return nullptr;
      fast_rnnt::RunCuda(a, use_double, reinterpret_cast<uintptr_t>(handle));
#else
      PyErr_SetString(PyExc_RuntimeError, "Built without CUDA support");
      return nullptr;
#endif
    }
  } catch (const std::exception &error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject *WithCuda(PyObject *, PyObject *) {
#ifdef FT_WITH_CUDA
  Py_RETURN_TRUE;
#else
  Py_RETURN_FALSE;
#endif
}

PyMethodDef methods[] = {
    {"_run", Run, METH_VARARGS, nullptr},
    {"with_cuda", WithCuda, METH_NOARGS, "Whether CUDA kernels are included."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fast_rnnt_native", nullptr, -1,
                      methods};
} // namespace

PyMODINIT_FUNC PyInit__fast_rnnt_native() { return PyModule_Create(&module); }

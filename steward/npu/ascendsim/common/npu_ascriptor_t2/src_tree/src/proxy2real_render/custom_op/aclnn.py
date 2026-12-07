"""Bind ACLNN operators and keep tensor descriptors on a Torch NPU stream."""

import ctypes
from pathlib import Path

import torch


class _StreamWorkspace:
    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        self.buffers = []

    def address(self, size):
        if not size:
            return None
        if not self.buffers or self.buffers[-1].numel() < size:
            # Keep earlier addresses live for work already enqueued on this stream.
            with torch.npu.stream(self.stream):
                self.buffers.append(torch.empty(size, dtype=torch.uint8, device=self.device))
        return self.buffers[-1].data_ptr()


class _AclOp:
    def __init__(self, library, name, inputs, attributes, outputs, workspace):
        ptr = ctypes.c_void_p
        self.name = name
        self.workspace = workspace
        self.get_workspace = getattr(library, f"aclnn{name}GetWorkspaceSize")
        self.get_workspace.argtypes = (
            [ptr] * len(inputs) + [ctypes.c_int64] * len(attributes) + [ptr] * len(outputs)
            + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ptr)]
        )
        self.get_workspace.restype = ctypes.c_int32
        self.execute = getattr(library, f"aclnn{name}")
        self.execute.argtypes = [ptr, ctypes.c_uint64, ptr, ptr]
        self.execute.restype = ctypes.c_int32
        self.size = ctypes.c_uint64()
        self.executor = ptr()
        self.arguments = (*inputs, *attributes, *outputs,
                          ctypes.byref(self.size), ctypes.byref(self.executor))

    def launch(self):
        status = self.get_workspace(*self.arguments)
        if status:
            raise RuntimeError(f"{self.name} GetWorkspaceSize returned {status}")
        size = self.size.value
        address = self.workspace.address(size)
        status = self.execute(address, size, self.executor, self.workspace.stream.npu_stream)
        if status:
            raise RuntimeError(f"{self.name} launch returned {status}")


class _AclBindings:
    def __init__(self, device, cann_path, vendor, *, workspace=None):
        self.device = device
        self._owns_workspace = workspace is None
        if workspace is None:
            workspace = _StreamWorkspace(device, torch.npu.current_stream(device))
        elif workspace.device != device:
            raise ValueError("The batch and workspace must use the same NPU")
        self.stream = workspace.stream
        self._shared_workspace = workspace
        self._library = ctypes.CDLL(str(Path(vendor) / "op_api/lib/libcust_opapi.so"))
        api = ctypes.CDLL(str(Path(cann_path) / "lib64/libnnopbase.so"))
        ptr, dim_ptr = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)
        self._create = api.aclCreateTensor
        self._create.argtypes = [dim_ptr, ctypes.c_uint64, ctypes.c_int32, dim_ptr, ctypes.c_int64,
                           ctypes.c_int32, dim_ptr, ctypes.c_uint64, ptr]
        self._create.restype = ptr
        self._destroy = api.aclDestroyTensor
        self._destroy.argtypes = [ptr]
        self._destroy.restype = ctypes.c_int32
        self._descriptors = {}

    def _describe(self, tensor):
        key = id(tensor)
        registered = self._descriptors.get(key)
        if registered is not None:
            return registered[0]
        rank = tensor.ndim
        dims = (ctypes.c_int64 * rank)(*tensor.shape)
        strides = (ctypes.c_int64 * rank)(*tensor.stride())
        dtype = {torch.float32: 0, torch.int8: 2, torch.uint8: 4, torch.int32: 3, torch.int64: 9}[tensor.dtype]
        desc = self._create(dims, rank, dtype, strides, 0, 2, dims, rank, tensor.data_ptr())
        if not desc:
            raise RuntimeError("aclCreateTensor failed")
        # Keep the device buffer alive for the lifetime of its ACL descriptor.
        self._descriptors[key] = (desc, tensor)
        return desc

    def _bind(self, name, inputs, attrs, outputs):
        ins = tuple(self._describe(tensor) for tensor in inputs)
        outs = tuple(self._describe(tensor) for tensor in outputs)
        try:
            return _AclOp(self._library, name, ins, attrs, outs, self._shared_workspace)
        except AttributeError as exc:
            raise ValueError(f"The operator package does not provide {name}") from exc

    def close(self):
        self.stream.synchronize()
        for handle, _ in self._descriptors.values():
            self._destroy(handle)
        self._descriptors.clear()
        if self._owns_workspace:
            self._shared_workspace.buffers.clear()
        else:
            # The renderer keeps the current buffer for the next batch.
            del self._shared_workspace.buffers[:-1]

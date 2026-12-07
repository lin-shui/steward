"""Messages between the simulation process and the NPU worker.

Messages are pickled dicts of plain Python values only (``dict``, ``list``, ``tuple``, ``str``,
``bytes``, ``int``, ``float``, ``bool``, ``None``). NumPy arrays and scalars are converted to lists
and Python numbers before pickling, so the two processes may run different NumPy versions
(a NumPy 2 pickle references ``numpy._core``, which NumPy 1 cannot import). Pixel data does not
travel in messages; it goes through shared memory.
"""

import pickle

import numpy as np


def plain(value):
    """Return ``value`` with every NumPy array or scalar replaced by Python lists and numbers."""
    if isinstance(value, dict):
        return {plain(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(item) for item in value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value
    raise TypeError(f"Unsupported value in an NPU tex message: {type(value).__name__}")


def send(stream, message):
    pickle.dump(plain(message), stream, protocol=4)
    stream.flush()


def receive(stream):
    return pickle.load(stream)

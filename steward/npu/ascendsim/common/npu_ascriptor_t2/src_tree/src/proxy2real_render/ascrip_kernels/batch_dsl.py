"""Distribute vector cores across the camera buffers in a batch."""

import ascriptor.a2 as a


@a.func
def view_worker(views):
    core = a.vec_id()
    view = core % views
    worker = core // views
    workers = (a.vec_count() + views - 1 - view) // views
    return view, worker, workers

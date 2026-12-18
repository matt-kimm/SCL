"""SEG-Y response and class volume export with the source cube geometry."""

from itertools import product
from pathlib import Path

import numpy as np


def export_cube(output: np.ndarray, destination: str, template: str, data,
                start_ms: float, dt_ms: float) -> None:
    segyio = __import__("segyio")
    n_traces, n_samples = output.shape
    ilines, xlines = np.unique(data.inlines), np.unique(data.crosslines)
    spec = segyio.spec()
    with segyio.open(template, "r", ignore_geometry=True) as src:
        spec.format = src.format
        text_header = src.text[0]
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.ilines, spec.xlines = ilines, xlines
    spec.samples = np.arange(n_samples)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    trace_map = {(int(il), int(xl)): i for i, (il, xl) in enumerate(zip(data.inlines, data.crosslines))}
    with segyio.create(destination, spec) as dst:
        dst.text[0] = text_header
        dst.bin[segyio.BinField.Interval] = int(dt_ms * 1000)
        for output_i, (il, xl) in enumerate(product(ilines, xlines)):
            src_i = trace_map.get((int(il), int(xl)))
            if src_i is not None and src_i < n_traces:
                dst.trace[output_i] = output[src_i].astype(np.float32)
                x, y = int(round(data.x[src_i])), int(round(data.y[src_i]))
            else:
                dst.trace[output_i] = np.zeros(n_samples, dtype=np.float32)
                x = y = 0
            dst.header[output_i] = {
                segyio.TraceField.INLINE_3D: int(il),
                segyio.TraceField.CROSSLINE_3D: int(xl),
                segyio.TraceField.CDP_X: x,
                segyio.TraceField.CDP_Y: y,
                segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                segyio.TraceField.DelayRecordingTime: int(round(start_ms)),
            }

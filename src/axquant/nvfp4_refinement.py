"""Calibrate existing NVFP4 block scales against input-channel second moments."""

from __future__ import annotations

from typing import Any

from axquant.errors import ArtifactError
from axquant.nvfp4 import (
    _FP4_VALUES,
    _MIDPOINTS,
    BLOCK_SIZE,
    Nvfp4Tensor,
    _numpy,
    _scale_values,
    _shape,
    dequantize_nvfp4,
)


def refine_nvfp4_scales(
    weight: Any, encoded: Nvfp4Tensor, input_second_moment: Any, *, rows_per_chunk: int = 64
) -> Nvfp4Tensor:
    """Search two adjacent E4M3 codes on each side of each existing scale.

    Minimize sum(input_second_moment * squared weight error) per block. Ties
    preserve the original encoding. The matrix shape, scale convention and
    shared global scale remain suitable for the original packed linear layer.
    """
    np = _numpy()
    source = np.asarray(weight)
    rows, cols = _shape(tuple(source.shape))
    if (rows, cols) != encoded.shape or source.dtype.kind != "f" or rows_per_chunk < 1:
        raise ArtifactError("invalid NVFP4 refinement matrix or chunk size")
    moments = np.asarray(input_second_moment, dtype=np.float64)
    if moments.shape != (cols,) or not np.isfinite(moments).all() or (moments < 0).any():
        raise ArtifactError("expected one finite nonnegative input second moment per channel")
    if moments.max() > 0:
        moments = moments / moments.max()
    moments = moments.reshape(1, -1, BLOCK_SIZE)
    fp4 = np.asarray(_FP4_VALUES, dtype=np.float64)
    boundaries = np.asarray(_MIDPOINTS)
    scale_values = _scale_values(np).astype(np.float64)
    packed = np.asarray(encoded.packed).copy()
    scales = np.asarray(encoded.scale_bytes).copy()
    if packed.shape != (rows, cols // 2) or scales.shape != (rows, cols // BLOCK_SIZE):
        raise ArtifactError("wrong packed array dimensions for NVFP4 refinement")
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        chunk = source[start:stop].astype(np.float64)
        if not np.isfinite(chunk).all() or np.abs(chunk).max() > np.finfo(np.float32).max:
            raise ArtifactError("expected finite FP32-representable NVFP4 source weights")
        blocks = chunk.reshape(stop - start, -1, BLOCK_SIZE)
        part = Nvfp4Tensor(
            packed[start:stop],
            scales[start:stop],
            encoded.global_scale,
            chunk.shape,
            encoded.backend,
        )
        baseline = dequantize_nvfp4(part).reshape(blocks.shape)
        best_error = (moments * (blocks - baseline) ** 2).sum(axis=-1)
        initial_codes = scales[start:stop].astype(np.int16)
        for step in (-1, 1, -2, 2):
            codes = np.clip(initial_codes + step, 1, 126).astype(np.uint8)
            step_size = scale_values[codes][..., None] / encoded.global_scale
            magnitude = np.abs(blocks) / step_size
            nibbles = np.searchsorted(boundaries, magnitude).astype(np.uint8)
            odd_tie = (nibbles < 7) & ((nibbles & 1) == 1)
            nibbles += odd_tie & (magnitude == boundaries[np.minimum(nibbles, 6)])
            decoded = np.copysign(fp4[nibbles] * step_size, blocks).astype(np.float32)
            trial_error = (moments * (blocks - decoded) ** 2).sum(axis=-1)
            improve = trial_error < best_error
            nibbles |= np.signbit(blocks).astype(np.uint8) << 3
            trial_packed = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
            np.copyto(
                packed[start:stop].reshape(trial_packed.shape),
                trial_packed,
                where=improve[..., None],
            )
            np.copyto(scales[start:stop], codes, where=improve)
            best_error = np.minimum(best_error, trial_error)
    return Nvfp4Tensor(packed, scales, encoded.global_scale, encoded.shape, "numpy-calibrated")

"""Type stubs for the Rust extension module. Keep in sync with src/python/."""

import enum
import os
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import Self, final

import numpy as np
import numpy.typing as npt

__version__: str
FRAME_HEADER_DTYPE: np.dtype[np.void]
"""numpy dtype of a frame header, as in `FrameSource.headers`."""

# Pixel dtype: np.uint16 (the default when None) or np.uint32.
type PixelDTypeLike = type[np.uint16] | type[np.uint32] | np.dtype[np.uint16 | np.uint32] | None
# Cluster value dtype: np.int16 (the default when None) or np.int32.
type ClusterDTypeLike = type[np.int16] | type[np.int32] | np.dtype[np.int16 | np.int32] | None
type PathLike = str | os.PathLike[str]
# (n_rows, n_cols) of a frame, e.g. (400, 400).
type FrameShape = tuple[int, int]
# (height, width) of a cluster: (3, 3), (3, 5), (5, 3) or (5, 5).
type ClusterShape = tuple[int, int]

# --- pedestal -----------------------------------------------------------------

@final
class Pedestal:
    """Per-pixel running mean and standard deviation of the dark signal."""

    def __init__(self, shape: FrameShape, n_samples: int, dtype: PixelDTypeLike = None) -> None: ...
    @staticmethod
    def from_frames(frames: Frames) -> Pedestal:
        """Mean and standard deviation of the dark frames `source.frames()`."""
    @staticmethod
    def load(path: PathLike, dtype: PixelDTypeLike = None) -> Pedestal: ...
    def dump(self, path: PathLike) -> None: ...
    @property
    def mean(self) -> npt.NDArray[np.float64]: ...
    @property
    def std(self) -> npt.NDArray[np.float64]: ...
    @property
    def shape(self) -> FrameShape: ...
    @property
    def n_samples(self) -> np.uint32: ...
    @property
    def dtype(self) -> np.dtype[np.uint16 | np.uint32]: ...
    def update_mean(self) -> None: ...
    def update_std(self) -> None: ...

# --- cluster finders ----------------------------------------------------------

@final
class ClusterFinder:
    """Multi-threaded cluster finder."""

    def __init__(
        self,
        pedestal: Pedestal,
        n_sigma: float,
        n_threads: int | None = None,
        cluster_shape: ClusterShape = (3, 3),
        dtype: ClusterDTypeLike = None,
    ) -> None: ...
    @staticmethod
    def load(
        path: PathLike,
        pixel_dtype: PixelDTypeLike = None,
        cluster_shape: ClusterShape = (3, 3),
        dtype: ClusterDTypeLike = None,
    ) -> ClusterFinder: ...
    def dump(self, path: PathLike) -> None: ...
    def find_clusters(self, frames: Frames, sink: ClusterFile) -> None:
        """Writes the clusters of every frame of `frames` (`source.frames()`) to
        `sink`, as frames are done. The frames are read in Rust."""
    @property
    def cluster_shape(self) -> ClusterShape: ...
    @property
    def frame_shape(self) -> FrameShape: ...
    @property
    def dtype(self) -> np.dtype[np.int16 | np.int32]: ...
    @property
    def pixel_dtype(self) -> np.dtype[np.uint16 | np.uint32]: ...

# --- clusters -----------------------------------------------------------------

@final
class FrameClusters:
    """The clusters found in one frame."""

    def __init__(
        self,
        frame_index: int,
        ys: npt.ArrayLike,
        xs: npt.ArrayLike,
        values: npt.NDArray[np.int16] | npt.NDArray[np.int32],
    ) -> None: ...
    @property
    def frame_index(self) -> np.int32: ...
    @property
    def ys(self) -> npt.NDArray[np.uint16]: ...
    @property
    def xs(self) -> npt.NDArray[np.uint16]: ...
    @property
    def values(self) -> npt.NDArray[np.int16] | npt.NDArray[np.int32]:
        """Shape `(n, height, width)`."""
    @property
    def cluster_shape(self) -> ClusterShape: ...
    @property
    def dtype(self) -> np.dtype[np.int16 | np.int32]: ...
    def max_subclusters(self) -> SubClusters: ...
    def eta2(self) -> Etas: ...
    def full_eta2(self) -> Etas: ...
    def __len__(self) -> int: ...

@final
class SubClusters:
    """The brightest 2x2 sub-cluster of each cluster of a frame."""

    @property
    def frame_index(self) -> np.int32: ...
    @property
    def shift_xs(self) -> npt.NDArray[np.uint16]: ...
    @property
    def shift_ys(self) -> npt.NDArray[np.uint16]: ...
    @property
    def values(self) -> npt.NDArray[np.int16] | npt.NDArray[np.int32]:
        """Shape `(n, 2, 2)`."""
    @property
    def dtype(self) -> np.dtype[np.int16 | np.int32]: ...
    def eta2(self) -> Etas: ...
    def full_eta2(self) -> Etas: ...
    def __len__(self) -> int: ...

# --- eta ----------------------------------------------------------------------

@final
class Eta:
    def __init__(self, x: float, y: float, sum: int | np.int32) -> None: ...
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def sum(self) -> np.int32: ...

def eta2(values: Iterable[int], shift_x: int, shift_y: int) -> Eta:
    """Eta2 of `[top_left, top_right, bottom_left, bottom_right]`."""

def full_eta2(values: Iterable[int]) -> Eta:
    """Full eta2 of `[top_left, top_right, bottom_left, bottom_right]`."""

@final
class Etas:
    @property
    def xs(self) -> npt.NDArray[np.float64]: ...
    @property
    def ys(self) -> npt.NDArray[np.float64]: ...
    @property
    def sums(self) -> npt.NDArray[np.int32]: ...
    def __len__(self) -> int: ...

@final
class EtaKind(enum.Enum):
    Eta2 = ...
    FullEta2 = ...

@final
class Transform(enum.Enum):
    Conditional = ...
    Rosenblatt = ...

@final
class EtaHistogram:
    """3D histogram of `(eta_x, eta_y, energy)`, counts indexed `[ix, iy, ie]`."""

    def __init__(
        self,
        kind: EtaKind,
        x_edges: Iterable[float],
        y_edges: Iterable[float],
        energy_edges: Iterable[float],
        counts: npt.NDArray[np.float64] | None = None,
    ) -> None: ...
    def fill(self, clusters: FrameClusters | Iterable[FrameClusters]) -> int:
        """Returns how many clusters fell outside the bins."""
    @property
    def kind(self) -> EtaKind: ...
    @property
    def x_edges(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_edges(self) -> npt.NDArray[np.float64]: ...
    @property
    def energy_edges(self) -> npt.NDArray[np.float64]: ...
    @property
    def counts(self) -> npt.NDArray[np.float64]: ...
    def dump(self, path: PathLike) -> None: ...
    @staticmethod
    def load(path: PathLike) -> EtaHistogram: ...

@final
class Interpolator:
    def __init__(self, histogram: EtaHistogram, transform: Transform) -> None: ...
    @property
    def histogram(self) -> EtaHistogram: ...
    def to_uniform(self, eta: Eta) -> tuple[float, float] | None: ...
    def interpolate(self, clusters: FrameClusters) -> Photons: ...
    def dump(self, path: PathLike) -> None: ...
    @staticmethod
    def load(path: PathLike) -> Interpolator: ...

@final
class Photons:
    @property
    def frame_index(self) -> np.int32: ...
    @property
    def xs(self) -> npt.NDArray[np.float64]: ...
    @property
    def ys(self) -> npt.NDArray[np.float64]: ...
    @property
    def energies(self) -> npt.NDArray[np.int32]: ...
    @property
    def cluster_indices(self) -> npt.NDArray[np.uintp]: ...
    def __len__(self) -> int: ...

# --- files --------------------------------------------------------------------

class ClusterFile:
    """Base class of the cluster files; a context manager."""

    def write_clusters(self, clusters: FrameClusters) -> None: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    @property
    def cluster_shape(self) -> ClusterShape: ...
    @property
    def dtype(self) -> np.dtype[np.int16 | np.int32]: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

@final
class HDFClusterFile(ClusterFile):
    def __init__(
        self,
        path: str,
        cluster_shape: ClusterShape = (3, 3),
        dtype: ClusterDTypeLike = None,
    ) -> None: ...

@final
class LegacyClusterFile(ClusterFile):
    def __init__(
        self,
        path: str,
        cluster_shape: ClusterShape = (3, 3),
        dtype: ClusterDTypeLike = None,
    ) -> None: ...

@final
class MemoryClusterSink(ClusterFile):
    """Keeps the clusters of every frame in memory, in the order they are written."""

    def __init__(self, cluster_shape: ClusterShape = (3, 3), dtype: ClusterDTypeLike = None) -> None: ...
    @property
    def clusters(self) -> list[FrameClusters]:
        """A copy of the clusters written so far, one entry per frame."""
    def take_clusters(self) -> list[FrameClusters]:
        """The clusters written so far, leaving the sink empty."""

@final
class BlackHoleClusterFile(ClusterFile):
    def __init__(self, cluster_shape: ClusterShape = (3, 3), dtype: ClusterDTypeLike = None) -> None: ...

@final
class Frames:
    """The frames of a frame source, from `FrameSource.frames()`: read in Rust
    by `ClusterFinder.find_clusters`, from the first frame on every read."""

    @property
    def source(self) -> FrameSource: ...

class FrameSource:
    """Base class of the frame sources; a sequence of 2D frames."""

    def frames(self) -> Frames:
        """The frames, to pass to `ClusterFinder.find_clusters`."""

    @property
    def dtype(self) -> np.dtype[np.uint16 | np.uint32]: ...
    @property
    def shape(self) -> FrameShape: ...
    def header(self, index: int) -> np.void:
        """Numpy record with the header fields, e.g. `header["frame_number"]`."""
    @property
    def headers(self) -> npt.NDArray[np.void]:
        """Structured array `(n_frames,)` of all headers."""
    @property
    def frame_numbers(self) -> npt.NDArray[np.uint64]: ...
    def as_array(self) -> npt.NDArray[np.uint16] | npt.NDArray[np.uint32]:
        """`(n_frames, n_rows, n_cols)`; zero-copy and read-only for MmapRawDataFile."""
    def __array__(
        self, dtype: npt.DTypeLike = None, copy: bool | None = None
    ) -> npt.NDArray[np.generic]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> npt.NDArray[np.uint16] | npt.NDArray[np.uint32]: ...

@final
class RawDataFile(FrameSource):
    def __init__(self, path: str, shape: FrameShape, dtype: PixelDTypeLike = None) -> None: ...

@final
class MmapRawDataFile(FrameSource):
    def __init__(self, path: str, shape: FrameShape, dtype: PixelDTypeLike = None) -> None: ...

@final
class RawFramesGenerator(FrameSource):
    """Frames already in memory, paired with one header each.

    The arrays are read in place, not copied: do not change them while frames
    are being read.
    """

    def __init__(
        self,
        frames: npt.NDArray[np.uint16]
        | npt.NDArray[np.uint32]
        | Sequence[npt.NDArray[np.uint16]]
        | Sequence[npt.NDArray[np.uint32]],
        headers: npt.NDArray[np.void],
    ) -> None:
        """`frames`: a 3D array `(n_frames, n_rows, n_cols)` or a sequence of 2D
        arrays of one shape and dtype. `headers`: a 1D array of dtype
        `FRAME_HEADER_DTYPE`, one per frame (`ValueError` otherwise)."""

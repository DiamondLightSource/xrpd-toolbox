import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from functools import wraps
from pathlib import Path

import h5py
import numpy as np
from h5py import Dataset
from pyFAI.calibrant import get_calibrant
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


# TODO: Decide whether we can just use the normal logging within python
class AnalysisLogger:
    """A class that can be use as a logger to log data to a
    filepath and print at the same time - possibly superfluous"""

    def __init__(self, log_filepath: str | Path, logging: bool = True):
        self.log_filepath = log_filepath
        self.logging = logging

        if not os.path.exists(self.log_filepath):
            os.makedirs(os.path.dirname(self.log_filepath), exist_ok=True)
        elif os.path.exists(self.log_filepath) and (
            os.path.getsize(self.log_filepath) > 1e7
        ):
            os.remove(self.log_filepath)
            with open(self.log_filepath, "a+") as f:
                f.write("Log File for I11 Data Reduction\n")

        with open(self.log_filepath, "a+") as f:
            f.write("================================\n")
            f.write(f"Datetime: {datetime.now()}\n")
            f.write("================================\n")

    def log(self, *args, print_to_console: bool = True):
        if print_to_console:
            print(*args)

        if self.logging:
            with open(self.log_filepath, "a") as f:
                [f.write(str(m)) for m in args]
                f.write("\n")


class NexusDatasetMapper:
    def __init__(self, filepath: str | Path):
        self.filepath = str(filepath)
        self._mapping = defaultdict(list)
        self._build_mapping()

    def _build_mapping(self):
        """Scan file once and build dataset name → path mapping."""
        with h5py.File(self.filepath, "r") as f:

            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    dataset_name = name.split("/")[-1]
                    self._mapping[dataset_name].append(f"/{name}")

            f.visititems(visitor)

    def find(self, dataset_name):
        """
        Returns:
            - None if not found
            - Single string if exactly one match
            - List of paths if multiple matches
        """
        matches = self._mapping.get(dataset_name)
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        return matches

    def get(self, dataset_name, index=0):
        """
        Lazily open the file and return the h5py.Dataset object.

        NOTE:
        The returned dataset is only valid while the file is open.
        Use within a context manager.
        """
        paths = self._mapping.get(dataset_name)
        if not paths:
            raise KeyError(f"Dataset '{dataset_name}' not found.")

        path = paths[index]

        f = h5py.File(self.filepath, "r")
        return f[path]  # lazy dataset handle

    def keys(self):
        return list(self._mapping.keys())

    def items(self):
        return dict(self._mapping)


def h5_to_array(filepath: str | Path, data_path: str) -> np.ndarray:
    """Read a dataset from an HDF5 file and return it as a numpy array."""
    with h5py.File(filepath, "r", libver="latest", swmr=True) as file:
        data = file.get(data_path)
        if (data is not None) and isinstance(data, Dataset):
            return np.asarray(data)
        else:
            raise ValueError(f"Data is None at {data_path} in {filepath}")


def h5_to_string(filepath: str | Path, data_path: str) -> str:
    """Read a scalar dataset from an HDF5 file and return it as a string.

    Decodes bytes to str if needed.
    """
    with h5py.File(filepath, "r", libver="latest", swmr=True) as file:
        data = file.get(data_path)
        if (data is not None) and isinstance(data, Dataset):
            value = data[()]

            if isinstance(value, bytes):
                value = value.decode()

            return value

        else:
            raise ValueError(f"Data is None at {data_path} in {filepath}")


def h5_to_float(filepath: str | Path, data_path: str) -> float:
    """Read a scalar dataset from an HDF5 file and return it as a float."""
    with h5py.File(filepath, "r", libver="latest", swmr=True) as file:
        data = file.get(data_path)
        if (data is not None) and isinstance(data, Dataset):
            value = data[()]

            print(value)

            return float(value)

        else:
            raise ValueError(f"Data is None at {data_path} in {filepath}")


def get_entry(filepath: str | Path) -> str:
    with h5py.File(filepath, "r") as file:
        return list(file.keys())[0]


def dict_to_json(dict_to_save: dict, filepath: str | Path):
    with open(filepath, "w") as file:
        json.dump(dict_to_save, file, indent=4)


def copy_datapath_to_nexus(
    source_file: str | Path,
    destination_file: str | Path,
    source_path: str,
    destination_path: str,
) -> None:
    """
    Copy a detector group from a source NeXus file to a destination NeXus file.
    Overwrites the destination path if it already exists.
    """

    with h5py.File(source_file, "r") as src, h5py.File(destination_file, "a") as dst:
        if source_path not in src:
            raise KeyError(f"Source path not found: {source_path}")

        # Remove destination path if it exists (overwrite behavior)
        if destination_path in dst:
            del dst[destination_path]

        # Ensure parent group exists
        parent_path = destination_path.rsplit("/", 1)[0]
        dst.require_group(parent_path)

        # Copy the group recursively
        src.copy(source_path, dst, destination_path)


def normalise_to(
    data: Iterable[float | int],
    minval: float | int = 0,
) -> np.ndarray:
    """
    normalises an array
    minval is the minimum value that the
    processed array is scaled to.
    """

    data_array = np.array(data, dtype=float)

    return (data_array - minval) / (np.amax(data_array) - minval)


def normalise(data: np.ndarray | list, default_min: float = 1e-12) -> np.ndarray:
    """Normalises an array between 0 and 1, a specific version of normalise_to
    where minval is min(data)"""

    # Do not make this use normalise_to it keeps breaking for some reason

    array_min = float(np.amin(data))
    if array_min == 0.0:
        array_min = default_min

    return (data - np.min(data)) / (np.max(data) - array_min)


def read_number_of_frames_from_nxs(
    filepath: str | Path, datapath: str = "/entry/instrument/data"
) -> int:
    """Reads the number of frames from a NeXus file,
    given a filepath to the data and a datapath in the file.
    Returns 0 if not found or if the attribute is missing."""

    wait_for_finished_file(filepath, timeout=600)

    with h5py.File(filepath, "r", libver="latest", swmr=True) as file:
        dataset = file[datapath]

        assert isinstance(dataset, Dataset), (
            f"Expected a dataset at {datapath}, but found {type(dataset)}"
        )
        num_frames = dataset.shape[0]
        return int(num_frames)


def load_int_array_from_file(filepath: str | Path) -> np.ndarray:
    """
    File format is just a list of integers in a text file, one integer per line.

    If no file, will raise

    If empty file, will return no empty array.

    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} does not exist")
    elif os.path.getsize(filepath) == 0:
        return np.array([], dtype=int)
    else:
        return np.loadtxt(filepath, dtype=np.int64, comments="#", usecols=0, ndmin=1)


def create_bins(
    x: np.ndarray, rebin_step: float | int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create uniform bins for x, returning:
    - bin_edges: the edges of the bins
    - bin_centers: center of each bin
    - indices: which bin each x belongs to
    """
    bin_edges = np.arange(x.min(), x.max() + rebin_step, rebin_step)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    indices = np.digitize(x, bin_edges) - 1  # 0-based
    return bin_centers, bin_edges, indices


def bin_and_propagate_errors(
    x: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    rebin_step: float | int,
    error_calc: str = "max",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rebin diffraction data with overlap-corrected averaging.

    sum_counts=False:
        return the average diffraction pattern

    sum_counts=True:
        return the pattern scaled by the effective number of detector steps
    """
    # --- Validation ---
    if not (x.ndim == y.ndim == e.ndim == 1):
        raise ValueError("x, y, and e must be 1D arrays")
    if not (x.shape == y.shape == e.shape):
        raise ValueError("x, y, and e must have the same length")

    # detector data can be uint8 (sqrt -> float16), which overflows when binned
    x, y, e = np.array([x, y, e], dtype=np.float64)

    # --- Bin definition ---
    bin_centres, bin_edges, _ = create_bins(x, rebin_step)

    # Prevent last point from falling exactly on the final bin edge
    if x[-1] == bin_edges[-1]:
        x = x.copy()
        x[-1] -= rebin_step / 10_000

        # --- Bin statistics ---

    y_sums, _ = np.histogram(x, bins=bin_edges, weights=y)
    y2_sums, _ = np.histogram(x, bins=bin_edges, weights=y**2)
    e2_sums, _ = np.histogram(x, bins=bin_edges, weights=e**2)
    bin_counts, _ = np.histogram(x, bins=bin_edges)

    # # Effective scaling factor (heuristic)
    # scale_factpr = scale or np.max(bin_counts) - np.median(bin_counts)

    with np.errstate(divide="ignore", invalid="ignore"):
        intensity = y_sums / bin_counts

        # --- Errors ---
        # Internal (propagated) error
        prop_errors = np.sqrt(e2_sums) / bin_counts

        # External (sample) error with Bessel correction
        variance = (y2_sums - bin_counts * intensity**2) / (bin_counts - 1)
        std_errors = np.sqrt(variance)

        if error_calc in ("poisson", "internal"):
            errors = prop_errors
        elif error_calc in ("std_dev", "external"):
            # Invalidate bins with <2 points for external error
            std_errors[bin_counts < 2] = np.nan
            errors = std_errors
        elif error_calc in ("max", "best"):
            std_errors[bin_counts < 2] = 0
            errors = np.maximum(prop_errors, std_errors)
        else:
            raise ValueError(f"Invalid error_calc: {error_calc}")

        ##remove NaN's - bins without counts
        nan_mask = np.isnan(intensity)
        nan_index = np.where(nan_mask)[0]

        bin_centres = np.delete(bin_centres, nan_index)
        intensity = np.delete(intensity, nan_index)
        errors = np.delete(errors, nan_index)

    return bin_centres, intensity, errors


def bin_and_propagate_errors_norm(
    x: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    rebin_step: float | int,
    error_calc: str = "max",
    weighting: None | np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rebin diffraction data with overlap-corrected averaging.

    sum_counts=False:
        return the average diffraction pattern

    sum_counts=True:
        return the pattern scaled by the effective number of detector steps
    """
    # --- Validation ---
    if not (x.ndim == y.ndim == e.ndim == 1):
        raise ValueError("x, y, and e must be 1D arrays")
    if not (x.shape == y.shape == e.shape):
        raise ValueError("x, y, and e must have the same length")

    # --- Bin definition ---
    bin_centres, bin_edges, _ = create_bins(x, rebin_step)

    # Prevent last point from falling exactly on the final bin edge
    if x[-1] == bin_edges[-1]:
        x = x.copy()
        x[-1] -= rebin_step / 1e3

        # --- Bin statistics ---

    y_sums, _ = np.histogram(x, bins=bin_edges, weights=y)
    y2_sums, _ = np.histogram(x, bins=bin_edges, weights=y**2)
    e2_sums, _ = np.histogram(x, bins=bin_edges, weights=e**2)
    bin_counts, _ = np.histogram(x, bins=bin_edges)

    # # Effective scaling factor (heuristic)
    # scale_factpr = scale or np.max(bin_counts) - np.median(bin_counts)

    with np.errstate(divide="ignore", invalid="ignore"):
        intensity = y_sums

        # --- Errors ---
        # Internal (propagated) error
        prop_errors = np.sqrt(e2_sums)

        # External (sample) error with Bessel correction
        variance = (y2_sums - bin_counts * intensity**2) / (bin_counts - 1)
        std_errors = np.sqrt(variance)

        if error_calc == "poisson":
            errors = prop_errors
        elif error_calc == "std_dev":
            # Invalidate bins with <2 points for external error
            std_errors[bin_counts < 2] = np.nan
            errors = std_errors
        elif error_calc == "max":
            std_errors[bin_counts < 2] = 0
            errors = np.maximum(prop_errors, std_errors)
        else:
            raise ValueError(f"Invalid error_calc: {error_calc}")

        ##remove NaN's - bins without counts
        nan_mask = np.isnan(intensity)
        nan_index = np.where(nan_mask)[0]

        bin_centres = np.delete(bin_centres, nan_index)
        intensity = np.delete(intensity, nan_index)
        errors = np.delete(errors, nan_index)

        if weighting is not None:
            w_sums, _ = np.histogram(x, bins=bin_edges, weights=weighting)
            scale = np.delete(w_sums, nan_index)

            intensity = intensity / scale
            errors = errors / scale

    return bin_centres, intensity, errors


def save_to_xye(xye_filepath_out, x: np.ndarray, y: np.ndarray, e: np.ndarray):
    """Takes in 3 equal sized arrays and writes them to a typical XRPD csv/xye file"""
    xye_out_data = np.stack((x, y, e), axis=-1)
    np.savetxt(xye_filepath_out, xye_out_data, fmt="%.6f", delimiter=" ", newline="\n")


def save_data_to_h5(filepath: str | Path, dataset_path: str, data: np.ndarray) -> None:
    group_path, name = dataset_path.rsplit("/", 1)

    with h5py.File(filepath, "a") as file:
        if dataset_path in file:
            del file[dataset_path]

        group = file.require_group(group_path)
        group.create_dataset(name, data=data, compression="gzip", compression_opts=4)


def get_calibrant_peaks(calibrant_name: str, wavelength_in_ang: float):
    calibrant = get_calibrant(calibrant_name)
    calibrant.wavelength = wavelength_in_ang / 1e10
    observed_reflections_in_tth = calibrant.get_peaks("2th_deg")

    return observed_reflections_in_tth


def rebin_together(x1, y1, x2, y2, num_points=None):
    # 1. Define overlapping x-range
    xmin = max(x1.min(), x2.min())
    xmax = min(x1.max(), x2.max())

    # 2. Decide number of points
    if num_points is None:
        num_points = min(len(x1), len(x2))

    # 3. Create common evenly spaced grid
    x_common = np.linspace(xmin, xmax, num_points)

    # 4. Interpolate both datasets
    f1 = interp1d(x1, y1, kind="linear", bounds_error=False, fill_value="extrapolate")  # type: ignore
    f2 = interp1d(x2, y2, kind="linear", bounds_error=False, fill_value="extrapolate")  # type: ignore

    y1_interp = f1(x_common)
    y2_interp = f2(x_common)

    return x_common, y1_interp, y2_interp


def timeit(f):
    """use this as a decorator to time a function

    eg:

    @timeit
    def my_func()
        time.sleep(1)

    myfunc()

    - my_func took 1 seconds

    """

    @wraps(f)
    def wrap(*args, **kw):
        ts = time.time()
        result = f(*args, **kw)
        te = time.time()
        duration = te - ts
        print(f"{f.__name__} took {duration} seconds")
        return result

    return wrap


def parse_numbers_with_error(
    data: Sequence[str] | str | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Takes a str or list of str in the format 1.234(5)
    and returns two arrays: one with the numbers and one with the errors.
    ie 1.234(5) -> 1.234, 0.005"""

    arr = np.atleast_1d(np.array(data, dtype=str))
    arr = np.char.replace(arr, " ", "")

    # Split number and optional error
    num_str = np.char.partition(arr, "(")[:, 0]
    err_str = np.char.strip(np.char.partition(arr, "(")[:, 2], ")")
    err_str[err_str == ""] = "0"

    numbers = num_str.astype(float)

    # Compute decimal places safely as float
    decimals = np.where(
        np.char.find(num_str, ".") == -1,
        0,
        np.char.str_len(num_str) - np.char.find(num_str, ".") - 1,
    )
    errors = err_str.astype(float) * 10.0 ** (-decimals.astype(float))

    if isinstance(data, str):
        return numbers[0], errors[0]
    else:
        return numbers, errors


def cluster_points_auto(
    x: np.ndarray,
    y: np.ndarray,
    y_tol: float | None = None,
    x_gap: float | None = None,
):
    """
    Groups points based on:
    - Similar Y values (anchored to first point in group)
    - Local continuity in X

    Returns:
        labels: continuous group labels ordered left → right by X
        n_groups: number of groups
    """

    x = np.asarray(x)
    y = np.asarray(y)

    if y_tol is None:
        y_tol = (y.max() - y.min()) / 20

    if x_gap is None:
        x_gap = (x.max() - x.min()) / 5

    # IMPORTANT: sort by X first to enforce ordering consistency
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    n = len(x)
    labels_sorted = np.full(n, -1, dtype=int)

    n_groups = 0
    start = 0

    while start < n:
        end = start + 1

        while end < n:
            y_diff = abs(y_sorted[end] - y_sorted[start])
            x_diff = abs(x_sorted[end] - x_sorted[end - 1])

            if y_diff <= y_tol and x_diff <= x_gap:
                end += 1
            else:
                break

        labels_sorted[start:end] = n_groups
        n_groups += 1
        start = end

    # map back to original order
    labels = np.empty(n, dtype=int)
    labels[order] = labels_sorted

    return labels, n_groups


def processed_directory_and_filename(
    filepath: str | Path, nest_by_filename: bool = True
) -> tuple[str, str]:
    """Returns (and creates) the processed-data directory for filepath, plus
    its filename stem.

    By default the processed directory is nested under a subfolder named
    after filepath's stem, e.g. for /a/b/i15-1-12345.nxs this is
    /a/b/processed/i15-1-12345 - so that files derived from different nexus
    files never collide.

    Pass nest_by_filename=False for data that is shared across every file in
    a directory rather than specific to one of them (eg. a goniometer
    calibration), which should just go directly in /a/b/processed.
    """
    path = Path(filepath)

    base_dir = path.parent if path.suffix else path
    file_stem = path.stem  # filename without extension

    processed_dir = base_dir / "processed"
    if nest_by_filename:
        processed_dir = processed_dir / file_stem

    processed_dir.mkdir(parents=True, exist_ok=True)

    return str(processed_dir), str(file_stem)


def wait_for_file(
    filepath: str | Path,
    timeout: int | float | None = 30,
    poll_interval: int | float = 5,
) -> None:
    """Wait until filepath exists.

    Logs how long it has been waiting on every poll.

    Raises:
        TimeoutError: if the file does not appear within timeout seconds.
    """
    filepath = Path(filepath)
    start_time = time.monotonic()

    while not filepath.exists():
        duration = time.monotonic() - start_time

        if timeout is not None and duration >= timeout:
            raise TimeoutError(f"{filepath} does not exist after {timeout} seconds")

        logger.info(f"Waited {duration:.0f} seconds for {filepath}, does not exist yet")

        time.sleep(poll_interval)


def wait_for_written_file(
    filepath: str | Path,
    timeout: float | None = 300,
    poll_interval: float = 5,
    stable_for: float = 2.0,
) -> None:
    """Wait until filepath exists and its size has been stable for stable_for seconds.

    Raises:
        TimeoutError: if the file does not appear or
        finish writing within timeout seconds.
    """
    filepath = Path(filepath)
    start = time.monotonic()
    last_size: int | None = None
    stable_since = start

    while True:
        now = time.monotonic()

        try:
            size: int | None = filepath.stat().st_size
        except FileNotFoundError:
            size = None

        if size is not None and size == last_size and now - stable_since >= stable_for:
            return
        if size != last_size:
            last_size, stable_since = size, now

        if timeout is not None and now - start >= timeout:
            reason = "does not exist" if size is None else "did not finish writing"
            raise TimeoutError(f"{filepath} {reason} after {timeout} seconds")

        time.sleep(poll_interval)

        state = "does not exist yet" if size is None else "still being written"
        logger.info(
            f"Waited {now - start:.0f} seconds for {filepath} to finish, {state}"
        )


def _open_all(nexus_path: Path) -> None:
    """Open nexus_path and every file it links to,
    raising OSError if any can't be opened."""
    linked: set[Path] = set()

    def collect(
        name: str, link: h5py.HardLink | h5py.SoftLink | h5py.ExternalLink
    ) -> None:
        if isinstance(link, h5py.ExternalLink):
            linked.add(nexus_path.parent / link.filename)

    with h5py.File(nexus_path, "r") as f:
        f.visititems_links(collect)

    for path in linked:
        with h5py.File(path, "r"):
            pass


def wait_for_nexus(
    nexus_path: str | Path,
    timeout: float | None = 300,
    poll_interval: float = 5,
) -> None:
    """Wait until nexus_path and every file it links to can be opened for reading.

    Raises:
        TimeoutError: if any file is still missing or
        open for writing after timeout seconds.
    """
    nexus_path = Path(nexus_path)
    start = time.monotonic()

    while True:
        try:
            _open_all(nexus_path)
            return
        except OSError as e:  # includes FileNotFoundError
            error = e

        if timeout is not None and time.monotonic() - start >= timeout:
            raise TimeoutError(
                f"{nexus_path} or a file it links to could not be"
                "opened after {timeout} seconds"
            ) from error

        time.sleep(poll_interval)
        logger.info(
            f"Waited {time.monotonic() - start:.0f} seconds for {nexus_path}: {error}"
        )


def wait_for_finished_file(
    filepath: str | Path,
    timeout: float | None = 300,
    poll_interval: float = 5,
    stable_for: float = 2.0,
) -> None:

    filepath = Path(filepath)

    if filepath.suffix == ".nxs":
        wait_for_nexus(nexus_path=filepath)

    else:
        wait_for_written_file(
            filepath=filepath,
            timeout=timeout,
            poll_interval=poll_interval,
            stable_for=stable_for,
        )

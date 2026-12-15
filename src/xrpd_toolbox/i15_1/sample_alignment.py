"""Sample alignment utilities for the XRPD Toolbox.

This module provides a SampleAligner model for I15-1 XRPD data,
including peak detection, peak profile construction, and plotting.
"""

import math
import os
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from xrpd_toolbox.core import VALUES_ONLY, Parameter, XYEData
from xrpd_toolbox.fit_engine.background import (
    BackgroundType,
    ConstantBackground,
)
from xrpd_toolbox.fit_engine.fitting_core import (
    Model,
    RefinementBaseModel,
)
from xrpd_toolbox.fit_engine.peaks import (
    GaussianPeak,
    Peak,
    PeakType,
    calculate_profile,
    peak_factory,
)
from xrpd_toolbox.i15_1.eiger_500k import DEFAULT_MAX_SHAPE, EigerDataLoader
from xrpd_toolbox.plotting import DataPlot, FittedDataPlot
from xrpd_toolbox.utils.utils import (
    cluster_points_auto,
    h5_to_array,
    processed_directory_and_filename,
    wait_for_finished_file,
)


def is_flat(array: np.ndarray, threshold: float = 0.05) -> bool:
    """Check if the array is flat within a given threshold."""

    array = np.asarray(array, dtype=float)
    if array.ndim == 2 and array.shape[1] == 2:
        y = array[:, 1]
    elif array.ndim == 1:
        y = array
    else:
        raise ValueError("data must be a 1D array of y values or an (N, 2) array.")
    if y.size < 2:
        raise ValueError("Need at least two points.")

    median = np.median(y)
    tol = threshold * abs(median)

    above = y.max() - median
    below = median - y.min()
    return bool(above <= tol and below <= tol)


class SampleCenteringResult(RefinementBaseModel):
    """This is what contains the results and can
    be serisalised and sent back to the bluesky plan"""

    centre: float
    peaks: list[Peak]
    scores: list[float]


class SampleAligner(Model[XYEData]):
    """Model for aligning XRPD sample patterns using initial peak detection.

    The SampleAligner detects peaks from observed XYEData, groups them,
    constructs initial peak models, and evaluates the resulting profile
    together with an estimated background.
    """

    background: BackgroundType
    sample_and_capillary: list[PeakType] = []
    centre: float | None = None

    def get_peak_info(self, labels, peak_position, peak_intensity):
        """Summarize grouped peak detections into peak initialization data.

        Parameters
        ----------
        labels:
            Cluster labels for each detected peak.
        peak_position:
            X positions of the detected peaks.
        peak_intensity:
            Intensities of the detected peaks.

        Returns
        -------
        list[dict]
            A list of peak summaries containing group id, centre,
            amplitude, and FWHM estimates.
        """
        grouped_peaks = []

        group_numbers = np.unique(labels)

        for group in group_numbers:
            index = np.where(labels == group)[0]

            group_positions = peak_position[index]

            average_peak_position = np.median(group_positions)
            average_peak_intensity = np.median(peak_intensity[index])

            average_peak_spread = np.ptp(group_positions)

            if average_peak_spread == 0:
                average_peak_spread = np.ptp(self.data.x) / 20

            peak = {
                "group": int(group),
                "centre": float(average_peak_position),
                "amplitude": float(average_peak_intensity),
                "fwhm": float(average_peak_spread),
            }

            grouped_peaks.append(peak)

        return grouped_peaks

    def calculate_profile(self):
        """Calculate the combined peak profile plus background for the model.

        Returns
        -------
        numpy.ndarray
            The combined intensity profile evaluated at the current x positions.
        """
        return calculate_profile(
            self.data.x, self.sample_and_capillary
        ) + self.background.calculate(self.data.x)

    def get_initial_peaks(self, peak_type: str = "tophat", smoothing: int = 5):
        """Detect observed peaks and build initial peak models for fitting.

        Parameters
        ----------
        peak_type:
            The type of peak model to create for each detected peak.
        smoothing:
            Smoothing parameter for peak detection. Currently accepted for
            API compatibility but not applied in the current implementation.
        """
        peak_indexes = find_peaks(self.data.y)[0]

        peak_position = self.data.x[peak_indexes]
        peak_intensity = self.data.y[peak_indexes]

        labels, n_groups = cluster_points_auto(peak_position, peak_intensity)

        peaks = self.get_peak_info(labels, peak_position, peak_intensity)

        for peak in peaks:
            if math.isclose(peak["amplitude"], self.data.y.min(), rel_tol=0.1) or (
                peak["amplitude"] < 0
            ):
                continue
            else:
                peak_cls = peak_factory(peak_type)

                sample_peak = peak_cls(
                    amplitude=Parameter(peak["amplitude"], bounds=[0, np.inf]),
                    centre=Parameter(
                        peak["centre"], bounds=[self.data.x.min(), self.data.x.max()]
                    ),
                    fwhm=Parameter(peak["fwhm"], bounds=[0, np.inf]),
                )
                sample_peak.refine_all()
                sample_peak.normalised = False
                # assert isinstance(sample_peak.fwhm, Parameter)
                # sample_peak.fwhm.bounds = [
                #     0,
                #     float(np.ptp(self.data.x)),
                # ]
                self.sample_and_capillary.append(sample_peak)

            # plt.plot(self.data.x, self.calculate_profile())
            # plt.plot(self.data.x, self.data.y)
            # plt.scatter(peak_position, peak_intensity)
            # plt.show()

        # print(self.sample_and_capillary)
        # plt.scatter(peak_position, peak_intensity)
        # plt.plot(self.data.x, self.data.y)
        # plt.show()

    def get_plot_data(self):
        """Plot the observed data, calculated profile, background, and residual.

        The plot shows the observed intensities, the current fitted profile,
        the background model, and the residual (observed minus calculated).
        """
        if self.data.filepath is not None:
            title = os.path.basename(self.data.filepath)
        else:
            title = ""

        profile = calculate_profile(self.data.x, self.sample_and_capillary)
        profile = profile + self.background.calculate(self.data.x)

        plot_data = FittedDataPlot(
            title=title,
            x=self.data.x,
            y=self.data.y,
            calc=profile,
            diff=self.data.y - profile,
            background=self.background.calculate(self.data.x),
            data_type="Sample_Alignment",
            markers=np.array([self.centre]),
            filepath=self.data.filepath,
        )

        return plot_data

    def peaks_to_arrays(
        self, peaks: list[PeakType]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert a list of peaks into numpy arrays of centre, amplitude, and FWHM.

        Parameters
        ----------
        peaks:
            A list of peak model objects.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            Arrays containing peak centres, amplitudes, and FWHMs.
        """
        centres = [
            p.centre.value if isinstance(p.centre, Parameter) else p.centre
            for p in peaks
        ]
        amplitudes = [
            p.amplitude.value if isinstance(p.amplitude, Parameter) else p.amplitude
            for p in peaks
        ]
        fwhms = [
            p.fwhm.value if isinstance(p.fwhm, Parameter) else p.fwhm for p in peaks
        ]
        return np.array(centres), np.array(amplitudes), np.array(fwhms)

    def middle_elements(self, lst: list):
        """Return the central element(s) from a list.

        If the list length is odd, returns the middle three elements. If even,
        returns the two elements at the center of the list.
        """
        n = len(lst)
        mid = n // 2

        if n % 2 == 0:
            return lst[mid - 1 : mid + 1]  # 2 elements
        else:
            return lst[mid - 1 : mid + 2]  # 3 elements

    def get_middle_peaks(self):
        """Return the central peaks from the current sample and capillary list.

        This is useful for selecting the most representative peaks from the
        middle of the detector pattern.
        """
        middle_peaks = self.middle_elements(self.sample_and_capillary)

        return middle_peaks

    def get_sample_centre(self) -> SampleCenteringResult:
        middle_peaks = self.get_middle_peaks()
        centres, amplitudes, fwhms = self.peaks_to_arrays(middle_peaks)

        scores = fwhms * amplitudes
        max_index = np.argmax(scores)

        sample_centre = centres[max_index]

        self.centre = sample_centre

        return SampleCenteringResult(
            centre=sample_centre, peaks=middle_peaks, scores=scores.tolist()
        )

    # def get_best_peaks(self):
    #     middle_peaks = self.get_middle_peaks()
    #     centres, amplitudes, fwhms = self.peaks_to_arrays(self.sample_and_capillary)

    #     scores = fwhms * amplitudes
    #     sort_index = np.argsort(scores)

    #     centre_distance = np.abs(centres - np.mean(centres))
    #     centre_distance[centre_distance == 0] = 1e-12

    #     centre_scores = normalise(np.log10(centre_distance))

    #     for cen, amp, fw, cs, score in zip(
    #         centres, amplitudes, fwhms, centre_scores, scores, strict=True
    #     ):
    #         print(cen, amp, fw, cs, score)


def sample_alignment_model_builder(
    data: XYEData | str, peak_type: str = "gaussian"
) -> SampleAligner:
    """Construct a SampleAligner from XYE data or a CSV file path, and a peak type
    A sample aligner is what is used to align an abtract data set (usually a sample)

    Parameters
    ----------
    data:
        XYEData instance or a path to a CSV file containing x, y, and e data.
    peak_type:
        The peak model type to use when generating initial peaks.

    Returns
    -------
    SampleAligner
        A model with estimated background and initial peak definitions.
    """
    if isinstance(data, str):
        data = XYEData.from_csv(data)

    background = ConstantBackground.estimate(data.x, data.y)
    sample_alignment_model = SampleAligner(data=data, background=background)
    sample_alignment_model.get_initial_peaks(peak_type=peak_type)

    return sample_alignment_model


def run_sample_alignment(data: XYEData | str) -> SampleAligner:
    gauss_model = sample_alignment_model_builder(data, "gaussian")
    _, gauss_model, gauss_result = gauss_model.refine_model()

    tophat_model = sample_alignment_model_builder(data, "tophat")
    _, tophat_model, tophat_result = tophat_model.refine_model()

    if gauss_result.cost < tophat_result.cost:
        print("gaussian wins")
        best_model = gauss_model
    else:
        print("top hat wins")
        best_model = tophat_model

    # sample_centre = best_model.get_best_peaks()
    best_model.get_sample_centre()

    # SampleCenteringResult(centre=sample_centre, peaks=)

    return best_model


def sample_alignement(
    xyedata: XYEData,
    name: str,
    beamline: str | None,
    detector_shape: tuple[int, int],
    save_file: str | Path | None = None,
):

    if np.amax(xyedata.y) < np.multiply(*detector_shape):
        noise_data = DataPlot(
            title=f"BAD {name} Sample_Alignment",
            x=xyedata.x,
            y=xyedata.y,
        )
        if beamline is not None:
            noise_data.publish(beamline=beamline)

        raise RuntimeError(
            f"The maximum number of counts in a frame is: {np.amax(xyedata.y)}"
            f"and the detector has {np.multiply(*detector_shape)} pixels"
            "There is no real signal. Is the shutter closed?"
            "Sample alignment cannot be peformed on noise"
        )

    elif is_flat(xyedata.y):
        flat_data = DataPlot(
            title=f"BAD {name} Sample_Alignment",
            x=xyedata.x,
            y=xyedata.y,
        )

        if beamline is not None:
            flat_data.publish(beamline=beamline)

        raise RuntimeError(
            "The data appears to be flat. Have you missed the sample? "
            "Is the shutter closed? "
            "Sample alignment cannot be performed."
        )

    best_model = run_sample_alignment(data=xyedata)

    sample_centre_result = best_model.get_sample_centre()

    plot_data = best_model.get_plot_data()
    # plot_data.plot()

    if beamline is not None:
        plot_data.publish(beamline=beamline)

    if save_file is not None:
        plot_data.plot(save_to=str(save_file))

    # plain numbers, not Parameters, for the bluesky plan
    return sample_centre_result.model_dump_json(context=VALUES_ONLY)


def sample_alignment_i15_1(
    filepath: str | Path,
    dataset_path: str = "/entry/instrument/fastcs_eiger/data",
    position_path: str = "/entry/instrument/hexapod/z",
    beamline: str | None = "i15-1",
    save: bool = False,
):
    if (beamline is not None) and (not beamline.startswith("i")):
        print(f"{beamline} must start with i, eg i15-1, or i11")

    if str(filepath).endswith(".csv"):
        xyedata = XYEData.from_csv(filepath)
    else:
        wait_for_finished_file(filepath, timeout=600)

        data = EigerDataLoader(filepath=filepath, eiger_data_path=dataset_path)
        summed_frames = data.sum_frames()
        # index = np.linspace(0, len(summed_frames), len(summed_frames))
        positions = h5_to_array(filepath, position_path)

        xyedata = XYEData(title="sample_alignment", x=positions, y=summed_frames)

    if save:
        processed_dir, file_name = processed_directory_and_filename(filepath)
        save_file = os.path.join(processed_dir, file_name + "_alignment_fit.png")
    else:
        save_file = None

    return sample_alignement(
        xyedata=xyedata,
        name=Path(filepath).stem,
        beamline=beamline,
        detector_shape=DEFAULT_MAX_SHAPE,
        save_file=save_file,
    )


def fake_sample_alignment_i15_1(
    filepath: str | Path,
    dataset_path: str = "/entry/instrument/fastcs_eiger/data",
    position_path: str = "/entry/instrument/hexapod/z",
    beamline: str | None = None,
    save: bool = False,
):

    wait_for_finished_file(filepath, timeout=600)

    sample_positions = h5_to_array(filepath, position_path)

    fake_centre = sample_positions[int(len(sample_positions) / 2)]
    fake_centre = float(fake_centre)

    fake_peak = GaussianPeak(
        amplitude=Parameter(1, refine=False, bounds=[0, np.inf]),
        centre=Parameter(fake_centre, refine=False),
        fwhm=Parameter(0.5, refine=False, bounds=[0, np.inf]),
    )

    fake_sample_centre_result = SampleCenteringResult(
        centre=fake_centre, peaks=[fake_peak], scores=[1.0]
    )

    if beamline is not None:
        calc = fake_peak.calculate(sample_positions)
        noise = np.random.normal(loc=0, scale=0.5, size=sample_positions.shape)

        plot_data = FittedDataPlot(
            title="fake_sample_alignment",
            x=sample_positions,
            y=fake_peak.calculate(sample_positions),
            calc=calc + noise,
            background=np.zeros_like(sample_positions),
            markers=[fake_centre],
        )

        plot_data.publish(beamline=beamline)

    return fake_sample_centre_result.model_dump_json()


if __name__ == "__main__":
    BEAMLINE = "i15-1"

    nexus_filepath = "/workspaces/outputs/i15-1/i15-1-98791.nxs"

    # sample_alignment_i15_1(nexus_filepath, beamline=None)

    # fake_sample_alignment_i15_1(
    #     nexus_filepath, position_path="/entry/instrument/tth/data", beamline=BEAMLINE
    # )

    folder = "/workspaces/xrpd-toolbox/src/xrpd_toolbox/i15_1/sample_alignment_data"

    sample_alignment_files = [os.path.join(folder, f) for f in os.listdir(folder)]

    print(sample_alignment_files)

    for filepath in sample_alignment_files:
        if ".csv" not in filepath:
            continue

        sample_centre_result = sample_alignment_i15_1(filepath, beamline=None)

        # print(sample_centre_result)

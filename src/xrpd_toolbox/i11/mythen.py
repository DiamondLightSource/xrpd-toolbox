import json
import logging
import math
import os
import re
from collections import OrderedDict
from collections.abc import Collection, Iterable
from functools import cached_property
from pathlib import Path
from shutil import copy
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from pydantic import Field, field_validator

from xrpd_toolbox import BASE_PATH
from xrpd_toolbox.core import XRPDBaseModel, XYEData
from xrpd_toolbox.data_loader import BaseDataLoader

# from xrpd_toolbox.fit_engine.peaks import fit_peaks
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.utils.messenger import Messenger
from xrpd_toolbox.utils.mythen_utils import channel_to_angle, modules_to_pixels
from xrpd_toolbox.utils.utils import (
    bin_and_propagate_errors,
    get_entry,
    load_int_array_from_file,
    processed_directory_and_filename,
    save_data_to_h5,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)


MYTHEN_CONFIG_DIR = BASE_PATH / "i11" / "config"
DEFAULT_BAD_CHANS = MYTHEN_CONFIG_DIR / "badchannels.txt"
DEFAULT_ANG_CAL = MYTHEN_CONFIG_DIR / "default_angcal.json"

LOCAL_CONFIG_FILE = BASE_PATH / "i11" / "config" / "mythen3_reduction_config.toml"

DEFAULT_LIVE_CONFIG_FILE = (
    "/dls_sw/i11/software/mythen3/diamond/mythen3_reduction_config.toml"
)
DEFAULT_LIVE_ANG_CAL_FILE = (
    "/dls_sw/i11/software/mythen3/diamond/ang_cal_020426_cen_639.5_least_squares.json"
)
DEFAULT_LIVE_BAD_CHANNEL_FILE = "/dls_sw/i11/software/mythen/badchannels.txt"


logger.info(f"{MYTHEN_CONFIG_DIR=}")
logger.info(f"{DEFAULT_BAD_CHANS=}")
logger.info(f"{DEFAULT_ANG_CAL=}")
logger.info(f"{DEFAULT_LIVE_CONFIG_FILE=}")
logger.info(f"{DEFAULT_LIVE_ANG_CAL_FILE=}")
logger.info(f"{DEFAULT_LIVE_BAD_CHANNEL_FILE=}")


# np.set_printoptions(threshold=sys.maxsize)

MODULES_IN_DETECTOR = 28
PIXELS_PER_MODULE = 1280
PSD_RADIUS = 762  # mm
MYTHEN_PIXEL_SIZE = 0.05  # mm

PIXEL_NUMBER = np.arange(PIXELS_PER_MODULE, dtype=np.int64)


class ModuleConversion(XRPDBaseModel):
    conv: float
    offset: float
    centre: float

    @property
    def module_sign(self) -> int:  # returns -1 or 1 depending on sign of conv
        return int(math.copysign(1, self.conv))

    @property
    def distance(self) -> float:
        """returns the theoretical distance of the module based on the conv"""
        return abs(MYTHEN_PIXEL_SIZE / self.conv)

    def return_raw_tth(self, zero_offset: float) -> np.ndarray:
        """this calculated the module raw tth, ie the tth of the detector
        without taking the delta angle into account"""

        raw_tth = channel_to_angle(
            pixel_number=PIXEL_NUMBER,
            centre=self.centre,
            conv=self.conv,
            module_offset=self.offset,
            zero_offset=zero_offset,
        )
        return raw_tth


# TODO: Make module_n a dict?
class AngularCalibration(XRPDBaseModel):
    beamline_offset: float | int
    module_0: ModuleConversion
    module_1: ModuleConversion
    module_2: ModuleConversion
    module_3: ModuleConversion
    module_4: ModuleConversion
    module_5: ModuleConversion
    module_6: ModuleConversion
    module_7: ModuleConversion
    module_8: ModuleConversion
    module_9: ModuleConversion
    module_10: ModuleConversion
    module_11: ModuleConversion
    module_12: ModuleConversion
    module_13: ModuleConversion
    module_14: ModuleConversion
    module_15: ModuleConversion
    module_16: ModuleConversion
    module_17: ModuleConversion
    module_18: ModuleConversion
    module_19: ModuleConversion
    module_20: ModuleConversion
    module_21: ModuleConversion
    module_22: ModuleConversion
    module_23: ModuleConversion
    module_24: ModuleConversion
    module_25: ModuleConversion
    module_26: ModuleConversion
    module_27: ModuleConversion


# TODO: "internal", "external", "best" in error calc have been added
# for backward compatibility but should remove
# also data_reduction_mode can be an int for backward compatibility but should remove

data_reduction_mode_mapping = {0: "step_scan", 1: "time_resolved", 2: "pump_probe"}


class MythenSettings(XRPDBaseModel):
    active_modules: list[int] = list(range(MODULES_IN_DETECTOR))
    bad_modules: list[int] = [4, 11, 17, 27]
    bad_channel_masking: bool = True
    zero_channel_masking: bool = True
    flatfield_filepath: str | Path = ""
    apply_flatfield: bool = False
    modules_in_flatfield: list[int] = list(range(MODULES_IN_DETECTOR))
    send_to_ispyb: bool = False
    rebin_step: float = 0.004
    default_counter: int = Field(default=0, ge=0, le=3)
    edge_bad_channels: int = 15
    error_calc: Literal["poisson", "std_dev", "max", "internal", "external", "best"] = (
        "poisson"
    )
    data_reduction_mode: Literal[
        "step_scan", "time_resolved", "pump_probe", "flat_field", "bad_pixel"
    ] = "step_scan"
    bad_channels_filepath: str | Path = DEFAULT_LIVE_BAD_CHANNEL_FILE
    angcal_filepath: str | Path = DEFAULT_LIVE_ANG_CAL_FILE
    normalise: bool = False

    @field_validator("bad_channels_filepath")
    @classmethod
    def validate_bad_chans(cls, value):

        if not Path(value).exists():
            return str(DEFAULT_BAD_CHANS)
        else:
            return str(value)

    @field_validator("angcal_filepath")
    @classmethod
    def validate_angcal_filepath(cls, value):

        if str(value).endswith(".off"):
            value = str(value).replace(".off", ".json")

        if not Path(value).exists():
            return str(DEFAULT_ANG_CAL)
        else:
            return str(value)

    @field_validator("data_reduction_mode", mode="before")
    @classmethod
    def validate_data_reduction_mode(cls, value):

        if isinstance(value, int):
            return data_reduction_mode_mapping[value]
        else:
            return value


class BadChannels:
    def __init__(
        self, filepath: str | Path, n_edge_bad_channels: int = 5, n_modules: int = 28
    ):
        self.filepath = filepath

        logger.info(f"BadChannels filepath = {self.filepath}")

        self.n_edge_bad_channels = n_edge_bad_channels
        self.n_modules = n_modules

        self.bad_channels = self.load_bad_channels()
        self.masks = self.bad_channels_to_mask()

    @property
    def edge_bad_channels(self):

        start_bad_chans = np.arange(0, self.n_edge_bad_channels, 1)
        end_bad_chans = np.arange(
            PIXELS_PER_MODULE - self.n_edge_bad_channels, PIXELS_PER_MODULE, 1
        )

        edge_bad_channels = []
        for m in range(self.n_modules):
            offset = m * PIXELS_PER_MODULE
            start_bad_chans = np.arange(offset, offset + self.n_edge_bad_channels, 1)
            end_bad_chans = np.arange(
                offset + PIXELS_PER_MODULE - self.n_edge_bad_channels,
                offset + PIXELS_PER_MODULE,
                1,
            )
            edge_bad_channels.append(start_bad_chans)
            edge_bad_channels.append(end_bad_chans)

        edge_bad_channels = np.concatenate(edge_bad_channels)
        edge_bad_channels = np.sort(edge_bad_channels)

        return edge_bad_channels

    def load_bad_channels(self):
        if not self.filepath:
            raise ValueError("Bad channels file path is not set.")
        self.bad_channels = load_int_array_from_file(self.filepath)
        self.bad_channels = np.append(self.bad_channels, self.edge_bad_channels)

        return self.bad_channels

    def _split_bad_channels_into_modules(self, bad_channels: np.ndarray):
        """Takes a long array eg. 0, 1, 67, 1285, 7655, 32000
        turns it into 28 arrays, [0, 1, 67], ... [1285], ... [7655], ...[32000]
        """

        bins = np.arange(
            0, MODULES_IN_DETECTOR * PIXELS_PER_MODULE + 1, PIXELS_PER_MODULE
        )
        indices = (
            np.digitize(bad_channels, bins) - 1
        )  # subtract 1 because digitize returns 1-based

        detector_bad_channels_per_module = [
            bad_channels[indices == i] for i in range(MODULES_IN_DETECTOR)
        ]

        return detector_bad_channels_per_module

    def bad_channels_to_mask(self) -> OrderedDict:
        """PyFAI considers masks with values equal to zero 0 as valid pixels (mnemonic:
        non zero pixels are masked out) - Therefore we keep the convention here
        https://pyfai.readthedocs.io/en/latest/conventions.html

        Takes the long araay of numbers and convert, used by the SLSDet Package
        and converts it to a module by module mask
        """

        bad_channel_mask = OrderedDict()

        bad_channels_per_module = self._split_bad_channels_into_modules(
            self.bad_channels
        )

        module_bad_channels = [
            bad_channels_per_module[f] - (PIXELS_PER_MODULE * f)
            for f in range(MODULES_IN_DETECTOR)
        ]

        for module in range(MODULES_IN_DETECTOR):
            mask = np.zeros(PIXELS_PER_MODULE, dtype=bool)
            mask[module_bad_channels[module]] = True
            bad_channel_mask[module] = mask

        return bad_channel_mask  # bad channels are denoted by 1


class MythenDataLoader(BaseDataLoader):
    def __init__(
        self,
        filepath: str | Path,
        counter: int = 0,
        modules: int | slice | Collection[int] = slice(None),
        frames: int | slice | Collection[int] = slice(None),
        mythen_data_path="mythen_nx",
    ):
        if not str(filepath).lower().endswith(".nxs"):
            raise ValueError(f"{filepath} should be a Nexus File!!")

        entry = get_entry(filepath)
        super().__init__(filepath, dataset_path=f"/{entry}/{mythen_data_path}/data")

        logger.info(f"MythenDataLoader filepath = {self.filepath}")
        logger.info(f"dataset_path = {self.dataset_path}")

        self.frames = frames
        self.modules = modules
        self.counter = counter
        self.mythen_data_path = mythen_data_path

        self.n_modules_in_data, self.n_frames = self.read_nxs_metadata()

        logger.info(f"{self.n_modules_in_data=}, {self.n_frames=}")

    @property
    def pixels_per_module(self):
        return PIXELS_PER_MODULE

    @property
    def module_ids(self) -> list[int]:
        """The detector module ids selected by self.modules, in order"""

        if isinstance(self.modules, int):
            return [self.modules]
        elif isinstance(self.modules, slice):
            return list(range(self.n_modules_in_data))[self.modules]
        else:
            return list(self.modules)

    @cached_property
    def data(self) -> np.ndarray:
        """The selected frames and modules - only read from file when first used"""
        return self.get_data(
            frames=self.frames, modules=self.modules, counter=self.counter
        )

    @cached_property
    def module_data(self) -> list[np.ndarray]:
        """self.data split into modules - only read from file when first used"""
        return np.array_split(self.data, len(self.module_ids), axis=-1)

    def get_module_data(self, n_module: int) -> np.ndarray:
        """Reads only the nth selected module from file, for the selected frames"""

        module_id = self.module_ids[n_module]

        return np.atleast_2d(
            self.get_data(frames=self.frames, modules=module_id, counter=self.counter)
        )

    def get_data(
        self,
        frames: int | Collection[int] | slice = slice(None),
        modules: int | Collection[int] | slice = slice(None),
        counter: int = 0,
    ) -> np.ndarray:
        if isinstance(modules, int) or isinstance(modules, Collection):
            pixels = modules_to_pixels(modules=modules)
        else:
            pixels = modules

        return np.asarray(self.dataset[frames, pixels, counter])

    @cached_property
    def delta_path(self) -> str:
        return f"/{self.entry}/{self.mythen_data_path}/delta"

    @cached_property
    def count_time_path(self) -> str:
        return f"/{self.entry}/instrument/{self.mythen_data_path}/count_time"

    @cached_property
    def positions(self) -> np.ndarray:
        try:
            return self._read_array(self.delta_path)
        except ValueError as e:
            print(f"{e} - returning 0")
            return np.array([0])

    @cached_property
    def durations(self) -> np.ndarray:
        return self._read_array(self.count_time_path)

    def read_nxs_metadata(self) -> tuple[int, int]:
        n_frames, n_pixels = self.dataset.shape[:2]
        n_modules_in_data = int(n_pixels / self.pixels_per_module)
        return n_modules_in_data, n_frames

    def load_all_data(self, counter: int = 0) -> np.ndarray:
        return self.get_data(frames=slice(None), modules=slice(None), counter=counter)


class MythenModule:
    def __init__(
        self,
        data: np.ndarray,
        conversion: ModuleConversion,
        beamline_offset: float,
        module_id: int,
        positions: np.ndarray,
        durations: np.ndarray | None = None,
        bad_channel_mask: np.ndarray | None = None,
    ):
        self.data = data
        self.conversion = conversion
        self.beamline_offset = beamline_offset
        self.positions = positions
        self.module_id = module_id

        if bad_channel_mask is None:
            self.bad_channel_mask = np.zeros(self.data.shape[-1], dtype=bool)
        else:
            self.bad_channel_mask = bad_channel_mask

        if durations is None:
            self.durations = np.ones(self.data.shape[0])
        else:
            self.durations = durations

    # @cached_property
    # def pixel_number(self) -> np.ndarray:
    #     """returns a 1d array of integers between 0 and 1280"""
    #     return PIXEL_NUMBER

    @cached_property
    def raw_tth(self) -> np.ndarray:
        """this calculated the module raw tth, ie the tth of the detector
        without taking the delta angle into account"""

        raw_tth = self.conversion.return_raw_tth(self.beamline_offset)

        return raw_tth

    @cached_property
    def positions_2d(self):
        positions_2d = np.broadcast_to(self.positions[:, np.newaxis], self.data.shape)
        return positions_2d

    @cached_property
    def duration_2d(self):
        duration_2d = np.broadcast_to(self.durations[:, np.newaxis], self.data.shape)
        return duration_2d

    @cached_property
    def tth_2d(self) -> np.ndarray:
        """Creates an array with the same shape as the data,
        with the tth values at the corresponding indexes"""

        tth_2d = np.broadcast_to(self.raw_tth, self.data.shape)
        tth_2d = tth_2d + self.positions[:, None]
        return tth_2d

    @cached_property
    def mask_2d(self) -> np.ndarray:
        """Creates an array with the same shape as the data,
        with the tth values at the corresponding indexes"""

        mask_2d = np.broadcast_to(self.bad_channel_mask, self.data.shape)
        return mask_2d

    @cached_property
    def unmasked_counts(self) -> np.ndarray:
        return self.data.flatten()

    @cached_property
    def unmasked_duration(self) -> np.ndarray:
        return self.duration_2d.flatten()

    @cached_property
    def unmasked_tth(self) -> np.ndarray:
        return self.tth_2d.flatten()

    @cached_property
    def unmasked_error(self) -> np.ndarray:
        return np.sqrt(self.unmasked_counts)

    @cached_property
    def counts(self) -> np.ndarray:
        masked_counts = self.data[:, ~self.bad_channel_mask]
        return masked_counts.flatten()

    @cached_property
    def duration(self) -> np.ndarray:
        duration = self.duration_2d[:, ~self.bad_channel_mask]
        return duration.flatten()

    @cached_property
    def tth(self) -> np.ndarray:
        masked_tth = self.tth_2d[:, ~self.bad_channel_mask]
        return masked_tth.flatten()

    @cached_property
    def error(self) -> np.ndarray:
        return np.sqrt(self.counts)

    @property
    def n_frames(self) -> int:
        return self.data.shape[0]

    def get_frame(self, frame: int) -> "MythenModule":
        """Returns a MythenModule containing only a single frame of this module"""

        frame_slice = slice(frame, frame + 1)

        return MythenModule(
            data=self.data[frame_slice],
            conversion=self.conversion,
            beamline_offset=self.beamline_offset,
            module_id=self.module_id,
            positions=self.positions[frame_slice],
            durations=self.durations[frame_slice],
            bad_channel_mask=self.bad_channel_mask,
        )


class MythenDetector:
    def __init__(
        self,
        filepath: str | Path,
        angular_calibration: AngularCalibration | None = None,
        settings: MythenSettings | None = None,
        xye_filepath_out: str | Path | None = None,
        output_directory: str | Path | None = None,
        filename_suffix: str = "",
        data_loader: type = MythenDataLoader,
    ):
        self.filepath = filepath
        self.filename_suffix = filename_suffix

        if str(self.filepath) == "dev":
            pass
        elif not os.path.exists(self.filepath):
            raise ValueError(f"{self.filepath} does not exist!!")

        self.file_dir = os.path.dirname(str(self.filepath))
        self.filename = str(Path(self.filepath).stem)

        self.output_directory = output_directory or os.path.join(
            str(self.file_dir), "processed"
        )

        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)

        self.processed_nexus_filepath = os.path.join(
            str(self.output_directory),
            f"{Path(self.filename).stem}_reduced_mythen3{self.filename_suffix}.nxs",
        )

        logger.info(f"{self.processed_nexus_filepath=}")

        # the raw nexus is copied the first time anything is saved to it
        self._processed_nexus_created = False

        self.xye_filepath_out = xye_filepath_out or os.path.join(
            self.output_directory,
            f"{self.filename}_summed_mythen3{self.filename_suffix}.xye",
        )

        logger.info(f"{self.xye_filepath_out=}")

        self.settings = settings or MythenSettings()

        logger.info(f"{self.settings=}")

        self.calibration = angular_calibration or AngularCalibration.load(
            self.settings.angcal_filepath
        )

        self.active_modules: list[int] = self.settings.active_modules
        self.bad_modules: list[int] = self.settings.bad_modules
        self.good_modules: list[int] = list(
            set(self.active_modules) - set(self.bad_modules)
        )
        self.ring1_modules: list[int] = list(range(0, 14))
        self.ring2_modules: list[int] = list(range(14, 28))

        self.active_ring1_modules: list[int] = sorted(
            set(self.active_modules) & set(self.ring1_modules)
        )
        self.active_ring2_modules: list[int] = sorted(
            set(self.active_modules) & set(self.ring2_modules)
        )

        self.bad_channels = BadChannels(
            filepath=self.settings.bad_channels_filepath,
            n_edge_bad_channels=self.settings.edge_bad_channels,
        )

        # mythen data loader, just loads the data,
        # it has no information about which modules are which

        self.mythen_data = data_loader(
            filepath=filepath, modules=self.settings.active_modules
        )

        self.contruct_modules()

    def _make_mythen_module_kwargs(self, n_module: int, nth_active_module: int):
        """MythenModule requires quite a lot of info,
        so it's easier to make a contructor of it's kwargs"""

        return {
            "data": self.mythen_data.get_module_data(n_module),
            "conversion": self.calibration[f"module_{nth_active_module}"],
            "beamline_offset": self.calibration.beamline_offset,
            "module_id": nth_active_module,
            "positions": self.mythen_data.positions,
            "durations": self.mythen_data.durations,
            "bad_channel_mask": self.bad_channels.masks[nth_active_module],
        }

    def get_module(self, mod: int, frame: int | None = None) -> MythenModule:
        """Returns the module, or just a single frame of it if frame is given"""

        if frame is None:
            return self.modules[mod]
        else:
            return self.modules[mod].get_frame(frame)

    @property
    def n_frames(self) -> int:
        return self.get_module(self.active_modules[0]).n_frames

    def contruct_modules(self):
        self.modules = OrderedDict()

        for n_module, nth_active_module in enumerate(self.settings.active_modules):
            module = MythenModule(
                **self._make_mythen_module_kwargs(n_module, nth_active_module)
            )

            self.modules[nth_active_module] = module

    def _generate_xye_and_durations(
        self, modules: Iterable[int], masked: bool = True, frame: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Concatenates the modules and sorts by tth, keeping the duration of each
        point in the same order. Uses every frame, or just one if frame is given"""

        selected_modules = [self.get_module(f, frame) for f in modules]

        logger.info(f"{selected_modules=}")

        if masked:
            module_tth_list = [m.tth for m in selected_modules]
            module_counts_list = [m.counts for m in selected_modules]
            module_errors_list = [m.error for m in selected_modules]
            module_duration_list = [m.duration for m in selected_modules]
        else:
            module_tth_list = [m.unmasked_tth for m in selected_modules]
            module_counts_list = [m.unmasked_counts for m in selected_modules]
            module_errors_list = [m.unmasked_error for m in selected_modules]
            module_duration_list = [m.unmasked_duration for m in selected_modules]

        unsorted_tth = np.concatenate(module_tth_list)
        unsorted_counts = np.concatenate(module_counts_list)
        unsorted_error = np.concatenate(module_errors_list)
        unsorted_duration = np.concatenate(module_duration_list)

        sort_indexes = np.argsort(unsorted_tth)

        tth = unsorted_tth[sort_indexes]
        counts = unsorted_counts[sort_indexes]
        error = unsorted_error[sort_indexes]
        duration = unsorted_duration[sort_indexes]

        return tth, counts, error, duration

    def generate_xye(
        self, modules: Iterable[int], masked: bool = True, frame: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenates the modules and sorts by tth. Uses every frame,
        or just a single frame if frame is given"""

        tth, counts, error, _ = self._generate_xye_and_durations(
            modules=modules, masked=masked, frame=frame
        )

        return tth, counts, error

    def generate_binned_xye(
        self,
        masked: bool = True,
        rebin_step: float = 0.004,
        error_calc: str = "poisson",
        normalise: bool = False,
        frame: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns the final dataset that you would use to generate a xye file,
        binned and all. Uses every frame, or just a single frame if frame is given
        """

        tth, counts, error, durations = self._generate_xye_and_durations(
            modules=self.good_modules, masked=masked, frame=frame
        )

        if normalise:
            counts = counts / durations
            error = error / durations

        binned_tth, binned_counts, binned_error = bin_and_propagate_errors(
            tth,
            counts,
            error,
            rebin_step=rebin_step,
            error_calc=error_calc,
        )

        return binned_tth, binned_counts, binned_error

    def communicate_with_control(
        self, xye_filepath_out: str | Path, send_to_ispyb: bool = False
    ):
        """
        Attempts to connect to i11-control and send a message indicating
        that a file has been processed. This will cause gda to plot the latest file

        Also may send xye to ispyb so that users can lookup data

        """

        daq = Messenger(host="i11-control")
        daq.connect()
        daq.send_file(str(xye_filepath_out))  # sends message to GDA

        if send_to_ispyb:
            daq.send_to_ispyb(
                str(self.filepath), str(xye_filepath_out)
            )  # sends to ispyb

    def save_step_scan_nexus(self, xyedata: XYEData):

        xye_names_and_data = {
            "tth": xyedata.x,
            "counts": xyedata.y,
            "error": xyedata.e,
        }

        self.save_data_to_nexus(
            self.processed_nexus_filepath,
            subpath="/xye",
            names_and_data=xye_names_and_data,
        )

        ring1_data, ring2_data = self.get_ring1_ring2_data()
        self.save_data_to_nexus(
            self.processed_nexus_filepath,
            subpath="/ring1",
            names_and_data={"data": ring1_data},
        )
        self.save_data_to_nexus(
            self.processed_nexus_filepath,
            subpath="/ring2",
            names_and_data={"data": ring2_data},
        )

        print(f"Data saved to: {self.processed_nexus_filepath}")

    def process_step_scan(self, plot: bool = False, control: bool = True):
        """Analyses the data using the settings provided by the MythenSettings class
        Takes all of the data from each module and each step of the multistep scan
        and calculates the tth for each delta position, orders them, concatenates
        and puts them into a single array. Bins it, and saves it to xye/nexus file"""

        self.binned_tth, self.binned_counts, self.binned_error = (
            self.generate_binned_xye(
                masked=self.settings.bad_channel_masking,
                rebin_step=self.settings.rebin_step,
                error_calc=self.settings.error_calc,
                normalise=self.settings.normalise,
            )
        )

        keep_index = np.argwhere(self.binned_tth > 0).flatten()
        self.binned_tth = self.binned_tth[keep_index]
        self.binned_counts = self.binned_counts[keep_index]
        self.binned_error = self.binned_error[keep_index]

        xye_data = XYEData(
            title=Path(self.filepath).stem,
            x=self.binned_tth,
            y=self.binned_counts,
            e=self.binned_error,
        )
        xye_data.save_to_xye(self.xye_filepath_out)

        self.save_step_scan_nexus(xye_data)

        return self.xye_filepath_out

    def get_ring1_ring2_data(self):
        first_ring_pixels = len(self.active_ring1_modules) * PIXELS_PER_MODULE
        # the data only has the active modules in it, in order, so works for
        # any data loader
        ring1_data = self.mythen_data.data[..., :first_ring_pixels]
        ring2_data = self.mythen_data.data[..., first_ring_pixels:]

        return ring1_data, ring2_data

    def save_data_to_nexus(
        self,
        processed_nexus_filepath,
        subpath: str,
        names_and_data: dict[str, np.ndarray],
        **kwargs,
    ):
        """Saves into the processed nexus file, which starts as a copy of the
        raw nexus file - the raw nexus file is never written to"""

        if not self._processed_nexus_created:
            copy(self.filepath, processed_nexus_filepath)
            self._processed_nexus_created = True

        for name, data in names_and_data.items():
            save_data_to_h5(
                processed_nexus_filepath,
                f"{self.mythen_data.entry}{subpath}/{name}",
                data,
                **kwargs,
            )

    def process_pump_probe(self):
        pass

    def process_time_resolved(self) -> list[str]:
        """Every frame is treated as its own dataset: each one is binned and
        saved to its own xye, in processed/<filename>/, suffixed with the frame
        number eg. <filename>_summed_mythen3_0.xye, <filename>_summed_mythen3_1.xye"""

        processed_dir, _ = processed_directory_and_filename(self.filepath)
        xye_stem = Path(self.xye_filepath_out).stem

        xye_filepaths = []

        for frame in range(self.n_frames):
            tth, counts, error = self.generate_binned_xye(
                masked=self.settings.bad_channel_masking,
                rebin_step=self.settings.rebin_step,
                error_calc=self.settings.error_calc,
                normalise=self.settings.normalise,
                frame=frame,
            )

            keep_index = np.argwhere(tth > 0).flatten()

            xye_filepath = os.path.join(processed_dir, f"{xye_stem}_{frame}.xye")

            logging.info(f"{frame=}, {xye_filepath=}")

            xye_data = XYEData(
                title=f"{Path(self.filepath).stem}_{frame}",
                x=tth[keep_index],
                y=counts[keep_index],
                e=error[keep_index],
            )
            xye_data.save_to_xye(xye_filepath)

            xye_filepaths.append(xye_filepath)

        print(f"{len(xye_filepaths)} frames saved to: {processed_dir}")

        return xye_filepaths

    def simulate_data(self, calibrant_name: str):
        pass

    def plot_diffraction(
        self, filepath: str | Path | None = None, calibrant: str | None = None
    ):
        plt.figure(figsize=(10, 7))

        zero_offset = -0.01

        tth, counts, error = self.generate_binned_xye(
            masked=self.settings.bad_channel_masking,
            rebin_step=self.settings.rebin_step,
            error_calc=self.settings.error_calc,
            normalise=self.settings.normalise,
        )

        if calibrant is not None:
            # si_tth = get_calibrant_peaks("Si", 0.828783)

            si = Structure.load_from_cif("/workspaces/XRPD-Toolbox/cifs/si.cif")
            si_reflections = si.calculate_reflections(0.828783)
            si_tth, si_intensity = si_reflections.two_theta, si_reflections.intensities

            background = np.amin(counts)

            phase_scale = (np.amax(counts) - background) / np.amax(si_intensity)

            print(phase_scale)

            for t, i in zip(si_tth, si_intensity, strict=True):
                print(t, i)

            si_intensity = phase_scale * si_intensity + background

            plt.scatter(
                si_tth + zero_offset,
                si_intensity,
                label="calibrant positions",
                color="red",
            )

        plt.errorbar(tth, counts, error, label="data")
        plt.legend(ncols=2)
        plt.xlabel("tth")
        plt.ylabel("Intensity (arb. units)")

        if filepath:
            plt.savefig(filepath)

        plt.show()
        plt.close()

        return tth, counts, error

    def plot_diffraction_by_mod(self, filepath: str | Path | None = None):
        plt.figure(figsize=(10, 7))

        print(self.good_modules)

        for module in self.good_modules:
            print(module)
            sort_index = np.argsort(self.modules[module].tth)
            tth = (self.modules[module].tth)[sort_index]
            counts = (self.modules[module].counts)[sort_index]

            plt.plot(
                tth,
                counts,
                label=str(self.modules[module].module_id),
            )
            # plt.text(
            #     np.mean(tth),
            #     np.amin(counts),
            #     str(self.modules[module].module_id),
            # )  # type: ignore

        plt.xlabel("tth")
        plt.ylabel("Intensity (arb. units)")
        plt.legend(ncols=2)

        if filepath:
            plt.savefig(filepath)

        plt.show()
        plt.close()


def convert_angcal_to_pydantic_json(
    ang_cal_json_path: str | Path, new_path: str | Path
):
    pydantic_dict = {}

    with open(ang_cal_json_path, "rb") as file:
        legacy_dict = json.load(file)

    pydantic_dict["beamline_offset"] = legacy_dict["beamline_offset"]

    for entry in legacy_dict.keys():
        numbers = re.findall(r"-?\d*\.?\d+", str(entry))

        if len(numbers) > 0:
            module = numbers[0]
            pydantic_dict[f"module_{module}"] = {
                "conv": legacy_dict[f"conv_{module}"],
                "offset": legacy_dict[f"offset_{module}"],
                "centre": legacy_dict["centre"],
            }

    pydantic_model = AngularCalibration.model_validate(pydantic_dict)
    pydantic_model.save_to_json(new_path)


def convert_angcal_to_new_pydantic_json(
    ang_cal_json_path: str | Path, new_path: str | Path
):
    pydantic_dict = {}
    module_conv_list = []

    with open(ang_cal_json_path, "rb") as file:
        legacy_dict: dict = json.load(file)

    for entry in legacy_dict.keys():
        numbers = re.findall(r"-?\d*\.?\d+", str(entry))

        if len(numbers) > 0:
            module = numbers[0]
            module_conv_list.append(
                {
                    "name": f"module_{module}",
                    "conv": legacy_dict[f"conv_{module}"],
                    "beamline_offset": legacy_dict[f"conv_{module}"],
                    "centre": legacy_dict["beamline_offset"],
                    "offset": legacy_dict["centre"],
                }
            )

    pydantic_dict["modules"] = module_conv_list
    pydantic_model = AngularCalibration(**pydantic_dict)
    pydantic_model.save_to_json(new_path)


if __name__ == "__main__":
    SI_DATA_FILE = BASE_PATH.parent.parent / "tests" / "data" / "i11" / "1410696.nxs"

    detector = MythenDetector(filepath=SI_DATA_FILE, filename_suffix="_test")

    detector.process_step_scan(control=False)
    print(detector.xye_filepath_out)

    detector.plot_diffraction()


#     print(PARENT_PATH)

#     CONFIG_FILE = "/workspaces/XRPD-Toolbox/config/i11/mythen3_reduction_config.toml"

#     DATA_FILE = "//host-home/projects/outputs/step_scan/1410289.nxs"

#     ANG_CAL = "/host-home/projects/outputs/mythen_calibration/processed/ang_cal_020426_cen_639.5_leastsq_[11, 17, 27]_new.json"  # noqa

#     settings = MythenSettings.load_from_toml(CONFIG_FILE)
#     # settings.bad_modules = list(range(27))
#     print("Loaded settings:", settings)

#     # print(DATA_FILE)

#     # MythenDataLoader(DATA_FILE)

#     BAD_CHAN_FILE = "/workspaces/XRPD-Toolbox/config/i11/badchannels.txt"

#     angular_calibration = AngularCalibration.load_from_json(ANG_CAL)
#     # angular_calibration.beamline_offset = -0.4979739

#     settings.bad_channels_filepath = BAD_CHAN_FILE

#     # DATA_FILE = "/workspaces/XRPD-Toolbox/examples/i11/step_scan/1414223.nxs"
#     DATA_FILE = "/host-home/projects/outputs/angular_calibration/1410289.nxs"

#     mythen3 = MythenDetector(
#         filepath=DATA_FILE,
#         settings=settings,
#         angular_calibration=angular_calibration,
#     )

#     tth, counts, error = mythen3.plot_diffraction(
#         filepath="/host-home/projects/outputs/diff.png", calibrant="Si"
#     )

#     # mythen3.plot_diffraction_by_mod()

#     quit()

#     active_modules = list(range(28))

#     for module in range(28):
#         module_name = f"module_{module}"
#         bad_modules = [f for f in active_modules if f != module]
#         settings.bad_modules = bad_modules

#         mythen3 = MythenDetector(
#             filepath=DATA_FILE,
#             settings=settings,
#             angular_calibration=angular_calibration,
#         )

#         tth, counts, error = mythen3.plot_diffraction(
#             filepath="/host-home/projects/outputs/peak_fits.png", calibrant="Si"
#         )

#         si_tth = get_calibrant_peaks("Si", wavelength_in_ang=0.828783)
#         peaks = fit_peaks(tth, counts, si_tth)

#         centres, amps, fwhms = map(
#             list, zip(*[(p.centre, p.amplitude, p.fwhm) for p in peaks], strict=True)
#         )

#         plt.plot(si_tth, centres - si_tth)
#         plt.ylabel("Fit Peak - Calc Peak (deg)")
#         plt.xlabel("tth of peak (deg)")
#         plt.savefig(f"/host-home/projects/outputs/peak_error_module_{module}.png")
#         plt.show()

#         # mythen3.plot_diffraction_by_mod()
#     # print(mythen3.counts_times)

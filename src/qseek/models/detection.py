from __future__ import annotations

import asyncio
import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import cached_property
from itertools import chain
from pathlib import Path
from random import uniform
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Self, Sequence
from uuid import UUID, uuid4

import numpy as np
from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
    PositiveFloat,
    PrivateAttr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)
from pyrocko.gui import marker
from pyrocko.model import Event
from pyrocko.squirrel.error import ConversionError

from qseek.features import EventFeaturesType
from qseek.images.base import ObservedArrival
from qseek.magnitudes import EventMagnitudeType
from qseek.models.detection_uncertainty import DetectionUncertainty
from qseek.models.location import Location
from qseek.models.station import Station
from qseek.tracers.base import ModelledArrival
from qseek.utils import (
    NSL,
    MeasurementUnit,
    PhaseDescription,
    filter_clipped_traces,
)

if TYPE_CHECKING:
    from pyrocko.trace import Trace

    from qseek.features.base import EventFeature
    from qseek.magnitudes.base import EventMagnitude
    from qseek.models.catalog import ReceiverCache
    from qseek.models.station import StationInventory
    from qseek.waveforms.base import WaveformProvider


logger = logging.getLogger(__name__)

FILENAME_DETECTIONS = "detections.jsonl"
FILENAME_RECEIVERS = "detections_receivers.jsonl"


class PhaseDetection(BaseModel):
    phase: PhaseDescription
    model: ModelledArrival
    observed: ObservedArrival | None = None
    station_delay: timedelta = timedelta(seconds=0.0)

    @field_validator("station_delay", mode="before")
    @classmethod
    def convert_delay(cls, v: timedelta | None) -> timedelta:
        # Remove None values, this is for compatibility with older detections
        if v is None:
            return timedelta(seconds=0.0)
        return v

    @property
    def traveltime_delay(self) -> timedelta | None:
        """Traveltime delay between observed and modelled arrival.

        Returns:
            timedelta | None: The time difference between the observed and modelled arrival,
            or None if the observed time is not available.
        """
        if self.observed:
            return self.observed.time - self.model.time
        return None

    def get_arrival_time(self, observed_only: bool = False) -> datetime:
        """Get observed time or modelled time, observed phase has priority.

        Args:
            observed_only (bool, optional): If True, only consider observed arrivals.
                Defaults to False.

        Returns:
            datetime: Arrival time

        Raises:
            ValueError: If observed_only is True and there is no observed arrival.
        """
        if observed_only and not self.observed:
            raise ValueError("No observed arrival available.")
        return self.observed.time if self.observed else self.model.time

    def _get_csv_dict(self) -> dict[str, Any]:
        prefix = self.phase
        csv_dict = {f"{prefix}.model.time": self.model.time}
        if self.observed:
            csv_dict[f"{prefix}.model.time"] = self.observed.time
        if self.traveltime_delay:
            csv_dict[f"{prefix}.traveltime_delay"] = (
                self.traveltime_delay.total_seconds()
            )
        return csv_dict

    def as_pyrocko_markers(
        self,
        modelled: bool = True,
        observed: bool = True,
    ) -> list[marker.PhaseMarker]:
        """Convert the observed and modeled arrivals to a list of Pyrocko PhaseMarkers.

        Args:
            modelled (bool, optional): Include modelled arrival. Defaults to True.
            observed (bool, optional): Include observed arrival. Defaults to True.

        Returns:
            list[marker.PhaseMarker]: List of Pyrocko PhaseMarker objects representing
                the phase detection.
        """
        if modelled:
            phase_picks = [
                marker.PhaseMarker(
                    nslc_ids=[()],  # Patched by Receiver.as_pyrocko_marker
                    tmax=self.model.time.timestamp(),
                    tmin=self.model.time.timestamp(),
                    kind=0,
                    phasename=f"{self.phase[-1]}mod",
                )
            ]
        else:
            phase_picks = []
        if observed and self.observed:
            phase_picks.append(
                marker.PhaseMarker(
                    nslc_ids=[()],  # Patched by Receiver.as_pyrocko_marker
                    tmax=self.observed.time.timestamp(),
                    tmin=self.observed.time.timestamp(),
                    automatic=True,
                    kind=1,
                    phasename=f"{self.phase[-1]}obs",
                )
            )
        return phase_picks


class Receiver(Station):
    phase_arrivals: dict[PhaseDescription, PhaseDetection] = {}

    def add_phase_detection(self, arrival: PhaseDetection) -> None:
        self.phase_arrivals[arrival.phase] = arrival

    def n_picks(self, phase: PhaseDescription | None = None) -> int:
        """Number of observations for all phases."""
        if phase:
            if phase in self.phase_arrivals:
                return int(self.phase_arrivals[phase].observed is not None)
            return 0
        return sum(
            arrival.observed is not None for arrival in self.phase_arrivals.values()
        )

    def get_arrival(self, phase: str) -> PhaseDetection:
        for arrival_phase, arrival in self.phase_arrivals.items():
            if arrival_phase.endswith(phase):
                return arrival
        raise KeyError(f"cannot find arrival for phase {phase}")

    def as_pyrocko_markers(
        self,
        modelled: bool = True,
        observed: bool = True,
    ) -> list[marker.PhaseMarker]:
        """Convert the phase arrivals to Pyrocko markers.

        Args:
            modelled (bool, optional): Include modelled arrivals. Defaults to True.
            observed (bool, optional): Include observed arrivals. Defaults to True.

        Returns:
            A list of Pyrocko PhaseMarker objects.
        """
        picks = []
        for pick in chain.from_iterable(
            (
                arr.as_pyrocko_markers(modelled, observed)
                for arr in self.phase_arrivals.values()
            )
        ):
            pick.nslc_ids = [(*self.nsl, "*")]
            picks.append(pick)
        return picks

    def get_arrivals_time_window(
        self,
        phase: PhaseDescription | None = None,
        observed_only: bool = False,
    ) -> tuple[datetime, datetime]:
        """Get the time window for phase arrivals.

        Args:
            phase (PhaseDescription | None): Optional phase description.
                If None, the time window for all arrivals is returned.
                Defaults to None.
            observed_only (bool, optional): If True, only consider observed arrivals.
                Defaults to False.

        Returns:
            tuple[datetime, datetime]: A tuple containing the start and end time of
                the phase arrivals.

        Raises:
            ValueError: If observed_only is True and there are no observed arrivals.
        """
        if phase:
            arrival = self.phase_arrivals[phase]
            start_time = arrival.get_arrival_time(observed_only=observed_only)
            return start_time, start_time
        times = [
            arrival.get_arrival_time(observed_only=observed_only)
            for arrival in self.phase_arrivals.values()
        ]
        return min(times), max(times)

    @classmethod
    def from_station(cls, station: Station) -> Self:
        return cls.model_construct(**station.model_dump())


class EventReceivers(BaseModel):
    event_uid: UUID | None = None
    receivers: dict[NSL, Receiver] = {}

    @field_validator("receivers", mode="before")
    @classmethod
    def _receivers_from_list(cls, value: Any) -> Any:
        # Receivers are stored as a list, keyed by NSL for the lookups
        if isinstance(value, list):
            return {(rcv := Receiver.model_validate(item)).nsl: rcv for item in value}
        return value

    @field_serializer("receivers")
    def _receivers_as_list(self, receivers: dict[NSL, Receiver]) -> list[Receiver]:
        return list(receivers.values())

    @computed_field
    @cached_property
    def n_receivers(self) -> int:
        """Number of receivers in the receiver set."""
        return len(self.receivers)

    def n_picks(self, phase: PhaseDescription | None = None) -> int:
        """Number of pick observations for a given phase.

        Args:
            phase (PhaseDescription | None): The phase description.
                If None, the total number of picks is returned.
                Defaults to None.

        Returns:
            int: The number of picks for the given phase.
        """
        if not self.receivers:
            return 0
        return sum(receiver.n_picks(phase) for receiver in self.receivers.values())

    def get_available_phases(self) -> set[PhaseDescription]:
        """Get the set of available phases in the receiver set."""
        phases = set()
        for receiver in self.receivers.values():
            phases.update(receiver.phase_arrivals.keys())
        return phases

    def get_num_phase_picks(self) -> dict[PhaseDescription, int]:
        """Get the number of picks for each phase.

        Returns:
            dict[PhaseDescription, int]: A dictionary with phase descriptions as keys and the number of
                picks as values.
        """
        phases = set()
        for receiver in self.receivers.values():
            phases.update(receiver.phase_arrivals.keys())
        return {
            f"{phase}": sum(
                receiver.n_picks(phase) for receiver in self.receivers.values()
            )
            for phase in phases
        }

    def get_rms(self) -> dict[PhaseDescription, float]:
        """Root mean square of the traveltime delays of the observed arrivals for a given phase.

        Args:
            phase (PhaseDescription | None): The phase description.
            If None, the RMS for all phases is returned.

        Returns:
            float | None: The RMS of the traveltime delays for the given phase, or
            None if there are no observed arrivals for the given phase.
        """
        delays = defaultdict(list)
        for receiver in self.receivers.values():
            for arrival_phase, arrival in receiver.phase_arrivals.items():
                if arrival.traveltime_delay is not None:
                    delays[arrival_phase].append(
                        arrival.traveltime_delay.total_seconds()
                    )
        return {
            phase: float(np.sqrt(np.mean(np.square(delays_list))))
            for phase, delays_list in delays.items()
        }

    def get_travel_time_pairs(
        self, origin_time: datetime
    ) -> dict[PhaseDescription, list[float]]:
        """Get pairs of observed travel times for each phase.

        If a receiver has only one phase, it is set to None.

        Returns:
            dict[PhaseDescription, list[float]]: A dictionary with phase descriptions as keys and lists of observed travel time differences (in seconds) as values.
        """
        origin_timestamp = origin_time.timestamp()
        arrival_time_pairs = defaultdict(list)
        available_phases = self.get_available_phases()

        for receiver in self.receivers.values():
            receiver_arrivals = dict.fromkeys(available_phases, None)
            for phase in available_phases:
                arrival = receiver.phase_arrivals.get(phase, None)
                if arrival and arrival.observed:
                    receiver_arrivals[phase] = (
                        arrival.observed.time.timestamp() - origin_timestamp
                    )

            if all(receiver_arrivals.values()):
                for phase, time in receiver_arrivals.items():
                    arrival_time_pairs[phase].append(time)

        return arrival_time_pairs

    async def get_waveforms(
        self,
        waveform_provider: WaveformProvider,
        seconds_before: float = 3.0,
        seconds_after: float = 5.0,
        phase: PhaseDescription | None = None,
        exclude_nsls: Iterable[NSL] | None = None,
        receivers: Iterable[Receiver] | None = None,
        channels: list[str] | None = None,
        picked_only: bool = False,
        want_incomplete: bool = True,
        crop_traces: bool = True,
    ) -> list[Trace]:
        """Retrieves and restitutes waveforms for a given waveform provider.

        Args:
            waveform_provider (WaveformProvider): The waveform provider.
            seconds_before (float, optional): Number of seconds before phase arrival
                to retrieve. Defaults to 2.0.
            seconds_after (float, optional): Number of seconds after phase arrival
                to retrieve. Defaults to 5.0.
            phase (PhaseDescription | None, optional): The phase description. If None,
                the whole time window is retrieved. Defaults to None.
            exclude_nsls (Iterable[NSL] | None, optional): NSLs to exclude from the
                retrieval. Defaults to None.
            receivers (list[Receiver] | None, optional): The receivers to retrieve
                waveforms for. If None, all receivers are retrieved. Defaults to None.
            channels (list[str], optional): The channels to retrieve. Defaults to ["*"].
            picked_only (bool, optional): Whether to retrieve only picked arrivals.
                Defaults to False.
            want_incomplete (bool, optional): Whether to return incomplete traces.
                Defaults to True.
            crop_traces (bool, optional): Whether to crop traces to receiver's
                phase arrival window. Defaults to True.

        Returns:
            list[Trace]: The restituted waveforms.
        """
        receivers = receivers or list(self.receivers.values())
        if exclude_nsls:
            exclude_nsls_set = set(exclude_nsls)
            receivers = [
                receiver
                for receiver in receivers
                if not any(ex_nsl.match(receiver.nsl) for ex_nsl in exclude_nsls_set)
            ]

        receiver_times: dict[Receiver, tuple[datetime, datetime]] = {}
        for rcv in receivers:
            try:
                receiver_times[rcv] = rcv.get_arrivals_time_window(
                    phase,
                    observed_only=picked_only,
                )
            except ValueError:
                continue

        times = list(chain.from_iterable(receiver_times.values()))
        receivers = list(receiver_times.keys())

        if not times:
            return []

        traces = await waveform_provider.get_traces(
            nsls=[receiver.nsl for receiver in receivers],
            start_time=min(times) - timedelta(seconds=seconds_before),
            end_time=max(times) + timedelta(seconds=seconds_after),
            want_incomplete=want_incomplete,
            channel_priorities=channels,
        )

        if crop_traces:
            for tr in traces:
                # Crop to receiver's phase arrival window
                receiver = self.get_receiver(tr.nslc_id[:3])
                tmin, tmax = receiver.get_arrivals_time_window(phase)
                tr.chop(
                    tmin.timestamp() - seconds_before,
                    tmax.timestamp() + seconds_after,
                )

        return traces

    async def get_waveforms_restituted(
        self,
        waveform_provider: WaveformProvider,
        stations: StationInventory,
        seconds_before: float = 2.0,
        seconds_after: float = 5.0,
        seconds_taper: float = 5.0,
        cut_off_taper: bool = True,
        phase: PhaseDescription | None = None,
        quantity: MeasurementUnit = "velocity",
        demean: bool = True,
        freq_limits: tuple[float, float, float, float] | None = None,
        filter_clipped: bool = False,
        exclude_nsls: Iterable[NSL] | None = None,
        receivers: Iterable[Receiver] | None = None,
        channels: list[str] | None = None,
        want_incomplete: bool = True,
    ) -> list[Trace]:
        """Retrieves and restitutes waveforms for a given squirrel.

        Args:
            waveform_provider (WaveformProvider): The waveform provider.
            stations (StationInventory): The station inventory to use for calculating
                the station responses.
            seconds_before (float, optional): Number of seconds before phase arrival
                to retrieve. Defaults to 2.0.
            seconds_after (float, optional): Number of seconds after phase arrival
                to retrieve. Defaults to 5.0.
            seconds_taper (float, optional): Number of seconds for cosine taper.
                Defaults to 5.0.
            cut_off_taper (bool, optional): Whether to cut off the taper.
                Defaults to True.
            phase (PhaseDescription | None, optional): The phase description. If None,
                the whole time window is retrieved. Defaults to None.
            quantity (MeasurementUnit, optional): The measurement unit.
                Defaults to "velocity".
            demean (bool, optional): Whether to demean the waveforms. Defaults to True.
            freq_limits (tuple[float, float, float, float] | None, optional): The
                limits for the frequency bandpass filter. If None
                the default limits are used. Defaults to None.
            remove_clipped (bool, optional): Whether to remove clipped traces.
                Defaults to False.
            exclude_nsls (Iterable[NSL] | None, optional): NSLs to exclude from the
                retrieval. Defaults to None.
            receivers (list[Receiver] | None, optional): The receivers to retrieve
                waveforms for. If None, all receivers are retrieved. Defaults to None.
            filter_clipped (bool, optional): Whether to filter clipped traces.
                Defaults to False.
            channels (list[str], optional): The channels to retrieve. Defaults to ["*"].
            want_incomplete (bool, optional): Whether to return incomplete traces.
                Defaults to True.

        Returns:
            list[Trace]: The restituted waveforms.
        """
        traces = await self.get_waveforms(
            waveform_provider=waveform_provider,
            phase=phase,
            seconds_after=seconds_after + seconds_taper,
            seconds_before=seconds_before + seconds_taper,
            exclude_nsls=exclude_nsls,
            receivers=receivers,
            channels=channels,
            want_incomplete=want_incomplete,
        )
        try:
            traces = filter_clipped_traces(traces) if filter_clipped else traces
        except TypeError as exc:
            logger.warning("cannot filter for clipped traces, %s", exc)
        if not traces:
            return []

        if quantity == "counts":
            if cut_off_taper:
                raise ValueError("cut_off_taper cannot be True when quantity is counts")
            return traces

        utc = timezone.utc
        responses = await stations.get_responses(
            traces=traces,
            start_time=datetime.fromtimestamp(min(tr.tmin for tr in traces), tz=utc),
            end_time=datetime.fromtimestamp(max(tr.tmax for tr in traces), tz=utc),
        )
        # The first response of a channel wins, as several epochs can match
        nslc_responses: dict[tuple[str, ...], Any] = {}
        for response in responses:
            nslc_responses.setdefault(response.codes[:4], response)

        def restitute() -> list[Trace]:
            restituted_traces = []
            for tr in traces:
                response = nslc_responses.get(tr.nslc_id)
                if response is None:
                    logger.warning("cannot find response for %s", ".".join(tr.nslc_id))
                    continue
                try:
                    effective_response = response.get_effective(input_quantity=quantity)
                except ConversionError:
                    logger.warning(
                        "cannot get effective response for %s", ".".join(tr.nslc_id)
                    )
                    continue
                tr_restituded = tr.transfer(
                    transfer_function=effective_response,
                    freqlimits=freq_limits
                    or (0.05, 0.1, 0.40 / tr.deltat, 0.45 / tr.deltat),
                    tfade=seconds_taper,
                    cut_off_fading=cut_off_taper,
                    demean=demean,
                    invert=True,
                )
                restituted_traces.append(tr_restituded)
            return restituted_traces

        # One thread for all traces, many small hops cost more than the transfers
        return await asyncio.to_thread(restitute)

    def get_receiver(self, nsl: NSL) -> Receiver:
        """Get the receiver object based on given NSL tuple.

        Args:
            nsl (tuple[str, str, str]): The network, station, and location tuple.

        Returns:
            Receiver: The receiver object matching the given nsl tuple.

        Raises:
            KeyError: If no receiver is found with the given nsl tuple.
        """
        try:
            return self.receivers[nsl]
        except KeyError:
            raise KeyError(f"cannot find station {'.'.join(nsl)}") from None

    def add(
        self,
        stations: Sequence[Station],
        phase_arrivals: list[PhaseDetection | None],
    ) -> None:
        """Add receivers to the receiver set.

        Args:
            stations: List of stations
            phase_arrivals: List of phase arrivals
        """
        for station, arrival in zip(stations, phase_arrivals, strict=True):
            if not arrival:
                continue
            nsl = station.nsl
            receiver = self.receivers.get(nsl)
            if receiver is None:
                receiver = self.receivers[nsl] = Receiver.from_station(station)
            receiver.add_phase_detection(arrival)

    def get_pyrocko_markers(
        self, modelled: bool = True, observed: bool = True
    ) -> list[marker.PhaseMarker]:
        """Get a list of Pyrocko phase markers from all receivers.

        Args:
            modelled (bool, optional): Include modelled arrivals. Defaults to True.
            observed (bool, optional): Include observed arrivals. Defaults to True.

        Returns:
            A list of Pyrocko phase markers.
        """
        return list(
            chain.from_iterable(
                (receiver.as_pyrocko_markers(modelled, observed) for receiver in self)
            )
        )

    # BaseModel.__iter__ yields the fields, this yields the items
    def __iter__(self) -> Iterator[Receiver]:  # ty: ignore[incompatible-method-override]
        return iter(self.receivers.values())


class EventDetection(Location):
    uid: UUID = Field(default_factory=uuid4)

    time: AwareDatetime = Field(
        ...,
        description="Detection time",
    )
    semblance: PositiveFloat = Field(
        ...,
        description="Detection semblance",
    )
    n_stations: int = Field(
        default=0,
        description="Number of stations in the detection.",
    )
    distance_border: PositiveFloat = Field(
        ...,
        description="Distance to the nearest border in meters. "
        "Only distance to NW, SW and bottom border is considered.",
    )
    in_bounds: bool = Field(
        default=True,
        description="Is detection in bounds, and inside the configured border.",
    )
    uncertainty: DetectionUncertainty | None = Field(
        default=None,
        description="Detection uncertainty.",
    )

    magnitudes: list[EventMagnitudeType] = Field(
        default=[],
        description="Event magnitudes.",
    )
    features: list[EventFeaturesType] = Field(
        default=[],
        description="Event features.",
    )

    _receivers: EventReceivers | None = PrivateAttr(None)

    _detection_idx: int | None = PrivateAttr(None)
    _receiver_cache: ReceiverCache | None = PrivateAttr(None)

    @model_validator(mode="wrap")
    @classmethod
    def materialize_receivers(cls, data: Any, handler) -> Self:
        self = handler(data)
        if "receivers" in data:
            self._receivers = EventReceivers.model_validate(data["receivers"])
        return self

    @field_validator("features", mode="before")
    @classmethod
    def migrate_features(cls, v: Any) -> list[EventFeaturesType]:
        # FIXME: Remove this migration
        if isinstance(v, dict):
            return v.get("features", [])
        return v

    def set_receiver_cache(self, receiver_cache: ReceiverCache) -> None:
        """Set the receiver cache for the detection model.

        Args:
            receiver_cache (ReceiverCache): The receiver cache instance.
        """
        self._receiver_cache = receiver_cache

    @property
    def magnitude(self) -> EventMagnitude | None:
        """Returns the magnitude of the event.

        If there are no magnitudes available, returns None.
        """
        return self.magnitudes[0] if self.magnitudes else None

    def clear_receivers(self):
        """Clear the receivers associated with the detection to free memory."""
        self._receivers = None

    def write_csv_line(
        self,
        file: Path,
        header: list[str] | None = None,
        jitter_location: float = 0.0,
    ) -> None:
        """Save the detection as a CSV line.

        Args:
            file (Path): The path to the CSV file.
            header (list[str], optional): The header to include in the CSV line.
                Defaults to None.
            jitter_location (float, optional): The amount of spatial jitter to apply.
                Defaults to 0.0.
        """
        detection = self.jitter_location(jitter_location) if jitter_location else self
        csv_dict = detection.get_csv_dict()
        header = header or list(csv_dict.keys())

        if not file.exists():
            file.write_text(",".join(header) + "\n")

        with file.open("a") as f:
            line = ",".join(str(csv_dict.get(key, '""')) for key in header)
            f.write(line + "\n")

    def write_pyrocko_event(self, file: Path, jitter_location: float = 0.0) -> None:
        """Write the detection as a Pyrocko event to a file.

        Args:
            file (Path): The path to the output file.
            jitter_location (float, optional): The amount of spatial jitter to apply.
                Defaults to 0.0.
        """
        detection = self.jitter_location(jitter_location) if jitter_location else self
        if not file.exists():
            file.write_text("%YAML 1.1\n")

        event = detection.as_pyrocko_event()
        with file.open("a") as f:
            f.write(event.dump())

    def set_index(self, index: int, force: bool = False) -> None:
        """Set the index of the detection.

        Args:
            index (int): The index to set.
            force (bool, optional): Whether to force the index to be set.
                Defaults to False.

        Returns:
            None
        """
        if not force and self._detection_idx is not None:
            raise AttributeError("cannot set index twice")
        self._detection_idx = index

    def set_uncertainty(self, uncertainty: DetectionUncertainty) -> None:
        """Set detection uncertainty.

        Args:
            uncertainty (DetectionUncertainty): detection uncertainty
        """
        self.uncertainty = uncertainty

    def add_magnitude(self, magnitude: EventMagnitude) -> None:
        """Add magnitude to detection.

        Args:
            magnitude (EventMagnitudeType): magnitude
        """
        for mag in self.magnitudes.copy():
            if type(magnitude) is type(mag):
                self.magnitudes.remove(mag)
        self.magnitudes.append(magnitude)

    def add_feature(self, feature: EventFeature) -> None:
        """Add feature to the feature set.

        Args:
            feature (EventFeature): Feature to add
        """
        self.features.append(feature)

    @computed_field
    @property
    def receivers(self) -> EventReceivers:
        """Retrieves the event receivers associated with the detection.

        Returns:
            EventReceivers: The event receivers associated with the detection.

        Raises:
            AttributeError: If the receivers cannot be fetched without a set rundir and
                detection index.
            ValueError: If the receivers cannot be fetched due to missing rundir
                and index, or if there is a UID mismatch between the fetched receivers
                and the detection.
        """
        if self._receivers is not None:
            return self._receivers

        if self._detection_idx is None:
            self._receivers = EventReceivers(event_uid=self.uid, receivers=[])
            return self._receivers

        if self._receiver_cache is None:
            raise AttributeError("cannot fetch receivers without set rundir")

        self._receivers = self._receiver_cache.get_receivers(
            self.uid,
            self._detection_idx,
        )

        return self._receivers

    @receivers.setter
    def receivers(self, receivers: EventReceivers) -> None:
        self._receivers = receivers

    @computed_field
    @property
    def n_picks(self) -> int:
        """Number of phase picks in the detection."""
        return self.receivers.n_picks()

    @computed_field
    @property
    def rms(self) -> float | None:
        """Root mean square of the traveltime delays of the observed arrivals."""
        rms = self.receivers.get_rms()
        if rms is None:
            return None
        return float(np.mean(list(rms.values())))

    def get_receiver_azimuths(self, observed_only: bool = True) -> dict[str, float]:
        """Get receiver azimuths.

        Args:
            observed_only (bool, optional): Return only observed azimuths.
                Defaults to False.

        Returns:
            dict[str, float]: Receiver azimuths
        """
        azimuths = {}
        for receiver in self.receivers:
            for arrival in receiver.phase_arrivals.values():
                if not arrival.observed and observed_only:
                    continue
                if receiver.nsl.pretty in azimuths:
                    continue
                azimuths[receiver.nsl.pretty] = self.azimuth_to(receiver)
        return azimuths

    def get_azimuthal_coverage(self, observed_only: bool = True) -> float:
        """Get azimuthal coverage of the detection.

        This is the reverse of the azimuthal gap: `360 - azimuthal_gap`.

        Args:
            observed_only (bool, optional): Consider only observed azimuths.
                Defaults to True.
        """
        return 360.0 - self.get_azimuthal_gap(observed_only)

    def get_azimuthal_gap(self, observed_only: bool = True) -> float:
        """Get maximum azimuthal gap of the detection.

        Args:
            observed_only (bool, optional): Consider only observed azimuths.
                Defaults to True.
        """
        azimuths = np.array(list(self.get_receiver_azimuths(observed_only).values()))
        azimuths[azimuths < 0.0] += 360.0
        if azimuths.size == 0:
            return 360.0

        azimuths_rolled = np.concatenate((azimuths, azimuths - 360.0))
        azimuths_rolled.sort()
        gaps = np.diff(azimuths_rolled)
        return float(gaps.max())

    def as_pyrocko_event(self) -> Event:
        """Get detection as Pyrocko event.

        Returns:
            Event: Pyrocko event
        """
        magnitude = self.magnitude
        return Event(
            name=self.time.isoformat(sep="T"),
            time=self.time.timestamp(),
            lat=self.effective_lat,
            lon=self.effective_lon,
            east_shift=0.0,
            north_shift=0.0,
            depth=self.effective_depth,
            magnitude=magnitude.average if magnitude else self.semblance,
            magnitude_type=magnitude.name if magnitude else "semblance",
            extras={
                "semblance": self.semblance,
                "n_stations": self.n_stations,
                "n_picks": self.n_picks,
            },
        )

    def get_csv_dict(self) -> dict[str, Any]:
        """Get detection as CSV line.

        Returns:
            dict[str, Any]: CSV line
        """
        csv_line = {
            "time": self.time,
            "lat": round(self.effective_lat, 6),
            "lon": round(self.effective_lon, 6),
            "depth": round(self.effective_depth, 2),
            "east_shift": round(self.east_shift, 2),
            "north_shift": round(self.north_shift, 2),
            "distance_border": round(self.distance_border, 2),
            "semblance": self.semblance,
            "azimuthal_coverage": self.get_azimuthal_coverage(),
            "n_stations": self.n_stations,
            "n_picks": self.n_picks,
            "rms": round(self.rms, 4) if self.rms is not None else None,
        }
        if self.uncertainty:
            csv_line.update(
                {
                    "uncertainty_horizontal": self.uncertainty.horizontal,
                    "uncertainty_vertical": self.uncertainty.vertical,
                }
            )
        for magnitude in self.magnitudes:
            csv_line.update(magnitude.csv_row())
        csv_line["WKT_geom"] = self.as_wkt()

        for key, value in csv_line.items():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                csv_line[key] = ""
        return csv_line

    @classmethod
    def csv_header(cls) -> list[str]:
        """Get CSV header for the detection.

        Returns:
            list[str]: CSV header
        """
        return [
            "time",
            "lat",
            "lon",
            "depth",
            "east_shift",
            "north_shift",
            "distance_border",
            "semblance",
            "azimuthal_coverage",
            "n_stations",
            "n_picks",
            "rms",
            "uncertainty_horizontal",
            "uncertainty_vertical",
            "WKT_geom",
        ]

    def get_pyrocko_markers(
        self, modelled: bool = True, observed: bool = True
    ) -> list[marker.EventMarker | marker.PhaseMarker]:
        """Get detections as Pyrocko markers.

        Args:
            modelled (bool, optional): Include modelled arrivals. Defaults to True.
            observed (bool, optional): Include observed arrivals. Defaults to True.

        Returns:
            list[marker.EventMarker | marker.PhaseMarker]: Pyrocko markers
        """
        event = self.as_pyrocko_event()

        pyrocko_markers: list[marker.EventMarker | marker.PhaseMarker] = [
            marker.EventMarker(event)
        ]
        for phase_pick in self.receivers.get_pyrocko_markers(modelled, observed):
            phase_pick.set_event(event)
            pyrocko_markers.append(phase_pick)
        return pyrocko_markers

    def export_pyrocko_markers(self, filename: Path) -> None:
        """Save detection's Pyrocko markers to file.

        Args:
            filename (Path): path to marker file
        """
        logger.debug("dumping detection's Pyrocko markers to %s", filename)
        marker.save_markers(self.get_pyrocko_markers(), str(filename))

    def jitter_location(self, meters: float) -> Self:
        """Randomize detection location.

        Args:
            meters (float): maximum randomization in meters

        Returns:
            EventDetection: spatially jittered detection
        """
        half_meters = meters / 2
        detection = self.model_copy()
        detection.east_shift += uniform(-half_meters, half_meters)
        detection.north_shift += uniform(-half_meters, half_meters)
        detection.depth += uniform(-half_meters, half_meters)
        return detection

    async def snuffle(
        self,
        waveform_provider: WaveformProvider,
        stations: StationInventory | None = None,
        restituted: bool | MeasurementUnit = False,
    ) -> None:
        """Open snuffler for detection.

        Args:
            waveform_provider (WaveformProvider): The waveform provider to use for
                retrieving waveforms.
            stations (StationInventory): The station inventory to use for retrieving
            restituted (bool, optional): Restitude the data. Defaults to False.
        """
        from pyrocko.trace import snuffle

        if restituted:
            if not stations:
                raise ValueError("stations must be provided when restituting data")
            traces = await self.receivers.get_waveforms_restituted(
                waveform_provider,
                stations,
                quantity="velocity" if restituted is True else restituted,
            )
        else:
            traces = await self.receivers.get_waveforms(
                waveform_provider, want_incomplete=False
            )
        snuffle(
            traces,
            markers=self.get_pyrocko_markers(),
            stations=[recv.as_pyrocko_station() for recv in self.receivers],
        )

    def __str__(self) -> str:
        # TODO: Add more information
        return str(self.time)

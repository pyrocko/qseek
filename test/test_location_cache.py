from __future__ import annotations

from qseek.models.detection import EventReceivers, Receiver
from qseek.models.location import Location


def test_unused_location_caches() -> None:
    """Loading a catalog should not initialize per-coordinate caches."""
    receiver = Receiver(
        network="XX", station="STA", location="00", lat=45, lon=90, elevation=800
    )
    original = EventReceivers(receivers={receiver.nsl: receiver})
    encoded = original.model_dump_json()
    restored = EventReceivers.model_validate_json(encoded)
    loaded = restored.receivers[receiver.nsl]
    assert not loaded.__pydantic_private__
    assert loaded.effective_lat_lon == (45, 90)
    assert loaded.origin().elevation == 800
    assert restored.model_dump_json() == encoded
    assert loaded == receiver


def test_lookup_does_not_change_equality() -> None:
    loc = Location(lat=45, lon=90, north_shift=500, depth=30, elevation=100)
    fresh = loc.model_copy()
    coords = loc.effective_lat_lon
    origin = loc.origin()
    assert loc == fresh
    assert loc.origin() is origin
    assert loc.effective_lat_lon is coords

    moved = loc.model_copy(update={"east_shift": 200, "depth": 50})
    assert moved.effective_lat_lon != coords
    assert moved.origin().elevation == 50
    assert loc.origin().elevation == 70
    assert loc.effective_lat_lon == coords
    loc.north_shift = 0
    assert loc.effective_lat_lon == (45, 90)
    loc.lon = 91
    assert loc.origin().lon == 91

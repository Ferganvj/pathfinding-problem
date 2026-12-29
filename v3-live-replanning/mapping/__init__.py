"""Map a room by walking through it with a depth camera (M9).

A walk is a series of depth pictures with the camera's position for each one: from an
iPhone with LiDAR, or from the rendered room. `RoomMapper` turns it into the same grid
snapshots the other map sources give, so the engine needs no changes.
"""
from .mapper import MapperParams, RoomMapper
from .walk import StrayWalk, WalkFrame, write_stray

__all__ = ["MapperParams", "RoomMapper", "StrayWalk", "WalkFrame", "write_stray"]

"""Project a Gazebo georeferenced ENU target into the actual PX4 GPS origin."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# Identical to CONSTANTS_RADIUS_OF_EARTH in PX4's src/lib/geo/geo.h.
PX4_EARTH_RADIUS_M = 6371000.0


@dataclass(frozen=True)
class WorldGeoreference:
    latitude_deg: float
    longitude_deg: float
    elevation_m: float

    @classmethod
    def from_sdf(cls, world):
        coordinates = ET.parse(Path(world)).getroot().find('world/spherical_coordinates')
        if coordinates is None:
            raise ValueError('Gazebo world has no spherical coordinate reference.')
        if coordinates.findtext('surface_model') != 'EARTH_WGS84':
            raise ValueError('Only WGS84 georeferenced worlds are supported.')
        if coordinates.findtext('world_frame_orientation', default='ENU') != 'ENU':
            raise ValueError('The Gazebo world must declare ENU orientation.')
        if float(coordinates.findtext('heading_deg', default='0')) != 0.0:
            raise ValueError('A rotated Gazebo reference needs an explicit heading transform.')
        return cls(float(coordinates.findtext('latitude_deg')),
                   float(coordinates.findtext('longitude_deg')),
                   float(coordinates.findtext('elevation')))

    def geodetic(self, position_enu):
        # Gazebo's local ENU tangent coordinates -> WGS84 geodetic coordinates.
        from pyproj import Transformer
        pipeline = ('+proj=pipeline +step +inv +proj=topocentric +ellps=WGS84 '
                    f'+lat_0={self.latitude_deg:.16g} +lon_0={self.longitude_deg:.16g} '
                    f'+h_0={self.elevation_m:.16g} +step +inv +proj=cart +ellps=WGS84')
        lon, lat, altitude = Transformer.from_pipeline(pipeline).transform(*position_enu)
        return float(lat), float(lon), float(altitude)


@dataclass(frozen=True)
class Px4GlobalOrigin:
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    timestamp_us: int

    @classmethod
    def from_mavlink(cls, message):
        return cls(message.latitude/1e7, message.longitude/1e7,
                   message.altitude/1000., int(message.time_usec))

    def project(self, latitude_deg, longitude_deg, altitude_m):
        # PX4 MapProjection::project in src/lib/geo/geo.cpp.
        lat, lon = np.deg2rad([latitude_deg, longitude_deg])
        ref_lat, ref_lon = np.deg2rad([self.latitude_deg, self.longitude_deg])
        cos_c = np.clip(np.sin(ref_lat)*np.sin(lat) + np.cos(ref_lat)*np.cos(lat)*np.cos(lon-ref_lon), -1., 1.)
        c = np.arccos(cos_c)
        k = 1. if c == 0. else c/np.sin(c)
        north = k*(np.cos(ref_lat)*np.sin(lat)-np.sin(ref_lat)*np.cos(lat)*np.cos(lon-ref_lon))*PX4_EARTH_RADIUS_M
        east = k*np.cos(lat)*np.sin(lon-ref_lon)*PX4_EARTH_RADIUS_M
        return np.array([north, east, self.altitude_m-altitude_m], dtype=float)

    def world_enu_to_ned(self, world, position_enu):
        return self.project(*world.geodetic(position_enu))

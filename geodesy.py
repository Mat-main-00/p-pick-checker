"""
Geodetic latitude / longitude / height → ECEF conversion on the GRS80 ellipsoid, and the
distance between two points (hypocentral distance).

The ellipsoid parameters are held as constants.
Intended for use around Japan.
"""

import numpy as np

# GRS80: semi-major axis (km), inverse flattening
A_KM = 6378.137
F_INV = 298.2572221


def llh_to_xyz(lat, lon, h):
    """
    Geodetic (lat [deg], lon [deg], h [km]) -> ECEF (x, y, z) [km].
    Scalars and 1-D ndarrays are both accepted.
    """
    f = 1.0 / F_INV
    e2 = f * (2.0 - f)

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    w = np.sqrt(1.0 - e2 * np.sin(lat_rad) ** 2)
    n = A_KM / w

    x = (n + h) * np.cos(lat_rad) * np.cos(lon_rad)
    y = (n + h) * np.cos(lat_rad) * np.sin(lon_rad)
    z = (n * (1.0 - e2) + h) * np.sin(lat_rad)

    return x, y, z


def distance(lat1, lon1, h1, lat2, lon2, h2) -> float:
    """
    Straight-line distance between two points [km]. h is the ellipsoidal height [km]
    (for a hypocenter, pass -depth_km).
    """
    x1, y1, z1 = llh_to_xyz(lat1, lon1, h1)
    x2, y2, z2 = llh_to_xyz(lat2, lon2, h2)
    return float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2))

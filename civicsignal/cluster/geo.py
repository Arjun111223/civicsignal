# -*- coding: utf-8 -*-
"""Geospatial primitives: great-circle distance, centroids and spread."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geo_distance_matrix(lats: Sequence[float], lons: Sequence[float]) -> np.ndarray:
    """Full pairwise great-circle distance matrix in km."""
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    return haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])


def centroid(lats: Sequence[float], lons: Sequence[float]) -> Tuple[float, float]:
    """Spherical centroid - safe across the antimeridian, unlike a plain mean."""
    lat = np.radians(np.asarray(lats, dtype=np.float64))
    lon = np.radians(np.asarray(lons, dtype=np.float64))
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    xm, ym, zm = x.mean(), y.mean(), z.mean()
    hyp = np.hypot(xm, ym)
    return float(np.degrees(np.arctan2(zm, hyp))), float(np.degrees(np.arctan2(ym, xm)))


def spread_metrics(lats: Sequence[float], lons: Sequence[float]) -> dict:
    """Radius (90th percentile), max extent and the centroid of a point set."""
    clat, clon = centroid(lats, lons)
    dist_km = haversine_km(clat, clon, np.asarray(lats), np.asarray(lons))
    return {
        "centroid_lat": clat,
        "centroid_lon": clon,
        "radius_m": float(np.percentile(dist_km, 90) * 1000.0) if len(dist_km) else 0.0,
        "max_extent_m": float(dist_km.max() * 1000.0) if len(dist_km) else 0.0,
        "mean_radius_m": float(dist_km.mean() * 1000.0) if len(dist_km) else 0.0,
    }


def bounding_box(lats: Sequence[float], lons: Sequence[float]) -> dict:
    return {
        "min_lat": float(np.min(lats)), "max_lat": float(np.max(lats)),
        "min_lon": float(np.min(lons)), "max_lon": float(np.max(lons)),
    }

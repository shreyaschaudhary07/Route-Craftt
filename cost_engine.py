import math
from dataclasses import dataclass


@dataclass
class CostEngine:
    """
    Computes monetary cost for different transport modes using
    a realistic stepped pricing model for Bengaluru.

    Bus / Metro stepped fares (rounded to whole rupees):
        0-2 km  -> Rs.10
        2-4 km  -> Rs.15
        4-6 km  -> Rs.20
        6-8 km  -> Rs.25
        8-10 km -> Rs.30
        ... +Rs.5 per additional 2 km band, capped at Rs.60 for bus, Rs.90 for metro.

    Auto uses a base fare of Rs.30 with stepped increments.
    Cab uses Rs.50 base + per-km after 2 km.
    Walk is always free.
    """

    def _stepped_fare(self, distance_km: float, base: float, step: float,
                      band_km: float = 2.0, cap: float = 90.0) -> float:
        """
        Returns a stepped fare:
          band 0 (0 to band_km]       -> base
          band 1 (band_km to 2*band_km] -> base + step
          band n                       -> base + n*step   (capped at cap)
        """
        if distance_km <= 0:
            return base
        band = math.ceil(distance_km / band_km) - 1  # 0-indexed band
        fare = base + band * step
        return min(fare, cap)

    def _surge_multiplier(self, mode: str, traffic_mult: float, weather_mult: float) -> float:
        """
        Apply surge only for on-road hired modes.
        """
        if mode not in {"auto", "cab"}:
            return 1.0
        traffic_component = 1.0 + max(0.0, traffic_mult - 1.0) * 0.5
        weather_component = 1.0 + max(0.0, weather_mult - 1.0) * 0.3
        return traffic_component * weather_component

    def leg_cost(
        self,
        mode: str,
        distance_km: float,
        *,
        traffic_mult: float = 1.0,
        weather_mult: float = 1.0,
    ) -> float:
        """Return the true stepped/base cost in rupees for an entire leg of a journey."""

        if mode == "walk":
            return 0.0

        if mode == "bus":
            # Stepped: Rs.10 base, +Rs.5 per 2 km band, max Rs.60
            raw = self._stepped_fare(distance_km, base=10, step=5, band_km=2.0, cap=60.0)
            return float(round(raw))

        if mode == "metro":
            # Stepped: Rs.10 base, +Rs.5 per 2 km band, max Rs.90
            raw = self._stepped_fare(distance_km, base=10, step=5, band_km=2.0, cap=90.0)
            return float(round(raw))

        if mode == "auto":
            # Base Rs.30, stepped +Rs.8 per 2 km band (surge applied), max Rs.200
            raw = self._stepped_fare(distance_km, base=30, step=8, band_km=2.0, cap=200.0)
            surge = self._surge_multiplier(mode, traffic_mult, weather_mult)
            return float(round(raw * surge))

        if mode == "cab":
            # Base Rs.50, then +Rs.12 per km after first 2 km (surge applied)
            base = 50.0
            extra = max(0.0, distance_km - 2.0) * 12.0
            surge = self._surge_multiplier(mode, traffic_mult, weather_mult)
            return float(round((base + extra) * surge))

        # Fallback for unknown modes
        return float(round(distance_km * 10.0))

    def cost(
        self,
        mode: str,
        distance_km: float,
        *,
        traffic_mult: float = 1.0,
        weather_mult: float = 1.0,
    ) -> float:
        """
        Pure linear cost strictly used as edge weights in graph routing (Dijkstra)
        to preserve additivity. Mode switch (boarding) base fares are evaluated separately.
        """
        if mode == "walk":
            return 0.0
        
        surge = self._surge_multiplier(mode, traffic_mult, weather_mult)
        
        if mode == "bus":
            return distance_km * 2.5
        if mode == "metro":
            return distance_km * 2.5
        if mode == "auto":
            return distance_km * 14.0 * surge
        if mode == "cab":
            return distance_km * 18.0 * surge
            
        return distance_km * 10.0

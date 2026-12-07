from dataclasses import dataclass
from typing import List, Tuple
import math


@dataclass(frozen=True)
class CitySpec:
    name: str
    archetype: str
    region: str
    center_lat: float
    center_lon: float
    box_km: float
    holdout: bool = False

    @property
    def utm_epsg(self) -> int:
        zone = int((self.center_lon + 180.0) // 6.0) + 1
        return (32600 if self.center_lat >= 0 else 32700) + zone

    def bbox_lonlat(self) -> Tuple[float, float, float, float]:
        half_km = self.box_km / 2.0
        dlat = half_km / 111.32
        dlon = half_km / (111.32 * max(0.2, math.cos(math.radians(self.center_lat))))
        return (
            round(self.center_lon - dlon, 5),
            round(self.center_lat - dlat, 5),
            round(self.center_lon + dlon, 5),
            round(self.center_lat + dlat, 5),
        )


ARCHETYPES = [
    "ARCH_ORGANIC",
    "ARCH_COURTYARD",
    "ARCH_GRID",
    "ARCH_SUBURB",
    "ARCH_ASIAN",
    "ARCH_MODERN",
]

CITIES: List[CitySpec] = [
    # 1. Osmanlı / Anadolu / Akdeniz Organik Dokusu
    CitySpec("istanbul_historic", "ARCH_ORGANIC", "med_anatolia", 41.012, 28.958, 7.0),
    CitySpec("istanbul_beyoglu",  "ARCH_ORGANIC", "med_anatolia", 41.045, 28.985, 7.0),
    CitySpec("istanbul_kadikoy",  "ARCH_ORGANIC", "med_anatolia", 40.992, 29.045, 7.0),
    CitySpec("izmir",             "ARCH_ORGANIC", "med_anatolia", 38.423, 27.145, 7.5),
    CitySpec("ankara",            "ARCH_MODERN",  "med_anatolia", 39.925, 32.854, 8.0),
    CitySpec("bursa",             "ARCH_ORGANIC", "med_anatolia", 40.188, 29.061, 7.0, holdout=True),
    CitySpec("athens",            "ARCH_ORGANIC", "med_anatolia", 37.984, 23.728, 7.5),
    CitySpec("cairo",             "ARCH_ORGANIC", "med_anatolia", 30.048, 31.248, 8.0),
    CitySpec("fes",               "ARCH_ORGANIC", "med_anatolia", 34.062, -4.978, 6.0),
    CitySpec("marrakech",         "ARCH_ORGANIC", "med_anatolia", 31.629, -7.989, 6.5),
    CitySpec("naples",            "ARCH_ORGANIC", "med_anatolia", 40.852, 14.268, 7.0),
    CitySpec("rome",              "ARCH_COURTYARD","med_anatolia", 41.902, 12.486, 7.5),
    CitySpec("venice",            "ARCH_ORGANIC", "med_anatolia", 45.437, 12.333, 4.5),

    # 2. Avrupa Ortaçağ, Kanal ve Haussmann Avlulu Bloklar
    CitySpec("paris",             "ARCH_COURTYARD", "europe_west", 48.860, 2.347, 8.5),
    CitySpec("barcelona",         "ARCH_COURTYARD", "europe_west", 41.391, 2.164, 7.5),
    CitySpec("madrid",            "ARCH_COURTYARD", "europe_west", 40.422, -3.702, 7.5),
    CitySpec("lisbon",            "ARCH_ORGANIC",   "europe_west", 38.718, -9.142, 6.5, holdout=True),
    CitySpec("amsterdam",         "ARCH_COURTYARD", "europe_west", 52.368, 4.895, 7.0),
    CitySpec("london",            "ARCH_COURTYARD", "europe_west", 51.515, -0.120, 8.5),
    CitySpec("prague",            "ARCH_COURTYARD", "europe_central", 50.082, 14.432, 7.5),
    CitySpec("vienna",            "ARCH_COURTYARD", "europe_central", 48.208, 16.370, 8.0),
    CitySpec("berlin",            "ARCH_COURTYARD", "europe_central", 52.518, 13.400, 8.5),
    CitySpec("munich",            "ARCH_COURTYARD", "europe_central", 48.137, 11.576, 7.5),
    CitySpec("zurich",            "ARCH_COURTYARD", "europe_central", 47.376, 8.540, 6.5),
    CitySpec("bologna",           "ARCH_COURTYARD", "europe_central", 44.495, 11.343, 6.5, holdout=True),

    # 3. Doğu Asya Yüksek Yoğunluk & Machiya Parselleri
    CitySpec("tokyo",             "ARCH_ASIAN", "east_asia", 35.685, 139.750, 9.0),
    CitySpec("kyoto",             "ARCH_ASIAN", "east_asia", 35.012, 135.762, 7.5, holdout=True),
    CitySpec("osaka",             "ARCH_ASIAN", "east_asia", 34.692, 135.502, 8.0),
    CitySpec("seoul",             "ARCH_ASIAN", "east_asia", 37.566, 126.978, 8.5),
    CitySpec("taipei",            "ARCH_ASIAN", "east_asia", 25.042, 121.535, 7.5),
    CitySpec("hong_kong",         "ARCH_ASIAN", "east_asia", 22.305, 114.172, 6.5),
    CitySpec("shanghai",          "ARCH_ASIAN", "east_asia", 31.230, 121.474, 8.5),
    CitySpec("beijing",           "ARCH_COURTYARD", "east_asia", 39.914, 116.404, 8.5),

    # 4. Kuzey Amerika Grid & Çıkmaz Sokak Banliyöleri
    CitySpec("manhattan",         "ARCH_GRID",   "north_america", 40.752, -73.982, 7.5),
    CitySpec("brooklyn",          "ARCH_GRID",   "north_america", 40.678, -73.944, 8.0),
    CitySpec("chicago",           "ARCH_GRID",   "north_america", 41.882, -87.632, 8.5, holdout=True),
    CitySpec("san_francisco",     "ARCH_GRID",   "north_america", 37.775, -122.425, 7.5),
    CitySpec("boston",            "ARCH_ORGANIC","north_america", 42.354, -71.064, 6.5),
    CitySpec("washington_dc",     "ARCH_GRID",   "north_america", 38.907, -77.032, 7.5),
    CitySpec("toronto",           "ARCH_GRID",   "north_america", 43.655, -79.383, 8.0),
    CitySpec("phoenix_suburb",    "ARCH_SUBURB", "north_america", 33.580, -111.900, 9.0),
    CitySpec("dallas_suburb",     "ARCH_SUBURB", "north_america", 33.040, -96.760, 9.0),
    CitySpec("irvine_suburb",     "ARCH_SUBURB", "north_america", 33.685, -117.795, 8.5),

    # 5. Latin Amerika & Planlı / Modernist Şehirler
    CitySpec("buenos_aires",      "ARCH_GRID",   "latam", -34.604, -58.388, 8.5),
    CitySpec("mexico_city",       "ARCH_GRID",   "latam", 19.432, -99.140, 8.5),
    CitySpec("bogota",            "ARCH_GRID",   "latam", 4.650, -74.080, 8.0),
    CitySpec("santiago",          "ARCH_GRID",   "latam", -33.445, -70.660, 8.0),
    CitySpec("brasilia",          "ARCH_MODERN", "latam", -15.798, -47.890, 8.0),

    # 6. Sovyet Mikrorayon, Doğu Avrupa & Küresel Modern
    CitySpec("moscow",            "ARCH_MODERN", "easteurope_global", 55.755, 37.618, 9.0),
    CitySpec("warsaw",            "ARCH_MODERN", "easteurope_global", 52.230, 21.012, 8.0),
    CitySpec("baku",              "ARCH_MODERN", "easteurope_global", 40.378, 49.845, 7.5),
    CitySpec("bucharest",         "ARCH_MODERN", "easteurope_global", 44.432, 26.102, 8.0),
    CitySpec("singapore",         "ARCH_MODERN", "easteurope_global", 1.310, 103.845, 8.0),
    CitySpec("dubai",             "ARCH_MODERN", "easteurope_global", 25.195, 55.272, 8.0),
    CitySpec("chandigarh",        "ARCH_MODERN", "easteurope_global", 30.736, 76.778, 7.5),
    CitySpec("melbourne",         "ARCH_GRID",   "easteurope_global", -37.814, 144.963, 7.5),
]

CITY_TO_ID = {c.name: i for i, c in enumerate(CITIES)}
ARCH_TO_ID = {a: i for i, a in enumerate(ARCHETYPES)}

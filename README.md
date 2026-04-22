<div align="center">

# RouteCraft

### A multi-modal transit planner for Bengaluru, powered by machine learning.

*Walk · Auto · Cab · BMTC bus · Namma Metro — ranked by cost, time, or a balance of both.*

![Python](https://img.shields.io/badge/Python-3.14-3776ab?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000?logo=flask&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2c8000)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-ee4c2c?logo=pytorch&logoColor=white)
![Leaflet](https://img.shields.io/badge/Leaflet-1.9-199900?logo=leaflet&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)
![Bengaluru](https://img.shields.io/badge/🇮🇳-Bengaluru-orange)

</div>

---

## ✨ Highlights

- 🗺️ **7 ranked route variants** per query — cheapest, fastest, balanced, plus single-mode views for cab / bus / metro / metro+cab.
- 🧠 **ML-driven traffic model** — trained on 8,936 real Bengaluru traffic observations. Two backends: **LightGBM (CPU)** and a **PyTorch MLP trained on Apple Metal (MPS) GPU**; graceful heuristic fallback when the area is outside the trained set.
- 🚦 **Traffic + weather + time-of-day aware** cost & time calculations over a multi-modal graph built from real BMTC GTFS data and Namma Metro line sequences.
- 🗺️ **Clean Google-Maps-style UI** — sidebar search, tabs for route variants, step-by-step directions with mode icons, live ML status panel, full-height Leaflet map with A/B pins.
- 🆓 **Completely free stack** — Leaflet + OpenStreetMap tiles, no API keys, no credit card.
- ⚡ **Graph cache** — first request per `(hour, weather)` takes ~20 s; repeats are ~15 ms.

<div align="center">
<sub>17.9% MAE reduction vs. baseline · 3,400+ ML-enriched edges per graph build · ~40 s to retrain both models on an M2</sub>
</div>

---

## 🚀 Quick start

```bash
# 1. Clone
git clone https://github.com/AYON-ARYAN/routecraft.git
cd routecraft

# 2. Create a venv and install dependencies
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 3. Run
.venv/bin/python app.py
# → http://127.0.0.1:5000
```

The dataset and pre-trained models are already committed, so the app works end-to-end on the first run. To retrain:

```bash
.venv/bin/python train_traffic_model.py
```

To use the PyTorch Apple Metal (MPS) backend at runtime:

```bash
TRAFFIC_MODEL_TYPE=mps_nn .venv/bin/python app.py
```

---

## 📊 Results at a glance

| Metric          | Baseline (mean) | LightGBM     | PyTorch MPS MLP |
| --------------- | --------------- | ------------ | --------------- |
| **Test MAE**    | 0.1457          | **0.1208**   | **0.1196**      |
| Improvement     | —               | −17.1 %      | −17.9 %         |
| Test R²         | —               | 0.140        | 0.159           |
| Train time (M2) | —               | ≈ 22.6 s     | ≈ 16.1 s        |

![Feature importance](models/feature_importance.png)

---

## 📖 What it is

A multi-modal transit planner for Bengaluru. Given a source, destination, preferred travel style, weather and time of day, it computes up to seven route variants across **walk / auto / cab / BMTC bus / Namma Metro** and ranks them by cost, time or a balance of both.

Traffic multipliers that feed into the time calculation are produced by a **machine-learning model** trained on 8,936 real observations of Bengaluru traffic. Two backends are trained side-by-side: **LightGBM (CPU)** and a small **PyTorch MLP on Apple Metal (MPS) GPU**. At runtime, either can be selected via an environment variable, and the system falls back to a heuristic when the query lands outside the trained area set.

The UI is a clean, Google-Maps–inspired single-page app: sidebar with search + results, full-height map with A/B pins and intermediate stops, tabs to switch between route variants, step-by-step directions, and live status of the ML model.

---

## Table of contents

1. [Feature summary](#feature-summary)
2. [Tech stack](#tech-stack)
3. [Architecture overview](#architecture-overview)
4. [Request flow end-to-end](#request-flow-end-to-end)
5. [Module reference](#module-reference)
6. [Data](#data)
7. [Machine-learning system](#machine-learning-system)
8. [API reference](#api-reference)
9. [Frontend](#frontend)
10. [Project structure](#project-structure)
11. [Setup from scratch](#setup-from-scratch)
12. [Running the app](#running-the-app)
13. [Training / retraining the ML model](#training--retraining-the-ml-model)
14. [Performance notes](#performance-notes)
15. [Known limitations](#known-limitations)
16. [Talking points for the project report](#talking-points-for-the-project-report)
17. [Future work](#future-work)

---

## Feature summary

- Multi-modal routing over a graph built from real BMTC GTFS + metro data + a curated list of ~75 Bengaluru hubs.
- Seven ranked route variants returned per query: Cheapest, Fastest, Balanced, Cab-only, Bus-only, Metro-only, Metro+Cab.
- Time-of-day and weather-aware cost/time model.
- ML-backed traffic prediction (LightGBM + PyTorch MPS), with graceful heuristic fallback.
- Deep-linked booking to Uber (with pickup/drop lat-long), BMTC & Metro (via Google Maps transit).
- Free, road-data map powered by Leaflet + OpenStreetMap tiles; no API keys required.
- Clean two-column UI: Google-Maps-style sidebar + map.

---

## Tech stack

| Area          | Technology                                                   |
| ------------- | ------------------------------------------------------------ |
| Web framework | Flask 3.x                                                    |
| Data handling | pandas, numpy                                                |
| ML            | LightGBM (CPU), PyTorch + MPS (Apple Silicon GPU), scikit-learn (metrics/encoders) |
| Persistence   | joblib for sklearn objects; `torch.save` for the NN          |
| Frontend      | Vanilla ES modules, no framework                             |
| Map           | Leaflet 1.9 + OpenStreetMap tiles                            |
| Fonts         | Inter (Google Fonts)                                         |
| Dataset       | [preethamgouda/banglore-city-traffic-dataset](https://www.kaggle.com/datasets/preethamgouda/banglore-city-traffic-dataset) — 8,936 rows × 16 cols, Jan 2022 → Aug 2024 |

Python version: **3.14** (project was built and tested on 3.14 inside a local venv).

---

## Architecture overview

```
┌──────────────────────────┐        ┌───────────────────────────────────────┐
│         Browser          │        │               Flask app               │
│                          │        │                                       │
│  index.html + app.js     │──POST──▶  /api/route                           │
│  Leaflet + OSM tiles     │◀──JSON─│   1. Resolve source / destination     │
│                          │        │   2. Build graph (cached per         │
└──────────────────────────┘        │      hour × weather)                  │
                                    │   3. Dijkstra → 7 route variants     │
                                    │   4. Summarise ML usage for UI       │
                                    └───────────────────────────────────────┘
                                                     │
                    ┌────────────────────────────────┼──────────────────────────────────┐
                    │                                │                                  │
           ┌────────▼────────┐             ┌─────────▼──────────┐             ┌────────▼────────┐
           │  Data loaders   │             │   Graph builder    │             │  Route engine   │
           │  locations, GTFS│             │  (MultiLayerGraph) │             │  Dijkstra +     │
           │  metro KML      │             │  time × cost × ML  │             │  pareto routes  │
           └─────────────────┘             └─────────┬──────────┘             └─────────────────┘
                                                     │
                                           ┌─────────▼──────────┐
                                           │   traffic_model    │
                                           │  heuristic layer   │
                                           └─────────┬──────────┘
                                                     │
                                           ┌─────────▼──────────┐
                                           │  services/         │
                                           │   traffic_ml.py    │
                                           │  (LightGBM | MPS)  │
                                           └────────────────────┘
```

The ML layer is **nested inside** the traffic model, not a replacement. The heuristic still runs when the ML layer returns `None` (e.g. for locations outside the 8 trained Bengaluru areas).

---

## Request flow end-to-end

What happens when a user clicks **Find routes**:

1. **Browser** (`static/app.js` → `findRoute`) POSTs JSON to `/api/route`:
   ```json
   { "source": "Koramangala", "destination": "Whitefield",
     "preference": "balanced", "weather": "Rain", "hour": 18 }
   ```

2. **Flask** (`app.py` → `api_route`):
   - Calls `traffic_model.reset_ml_state()` so the per-request ML hit counter starts at zero.
   - Runs `PlaceResolver` against the inputs; falls back to Nominatim geocoding for place names that are not in `locations.json`.
   - Splits into two branches:
     - **Full routing**: both endpoints resolved as transport nodes.
     - **Simplified routing**: at least one endpoint is a free-form place — emits walk / auto / cab without touching the graph.

3. **Graph build** (full routing only):
   - Key `(hour, weather)` is looked up in the in-process `_graph_cache`.
   - On miss, `MultiLayerGraphBuilder.build_graph(hour, weather)` creates `(location, mode)` nodes and edges.
   - For each edge, `time_engine.calculate_segment_time()` asks `traffic_model.get_traffic_multiplier(hour, mode, src, dst, weather=…)`.
   - `traffic_model` asks `services.traffic_ml.TrafficPredictor` for a `Travel Time Index` (TTI) for the source area.
     - If the area (or its alias) is one of the 8 trained areas, the model returns a TTI in ~[1.0, 1.5] — used as the zone bonus.
     - Otherwise, the heuristic zone penalty (MG Road, Silk Board, …) fires instead.
   - Every hit/miss increments module-level counters so the UI can show which segments used ML.
   - The full result (graph + an `ml_summary()` snapshot) is cached.

4. **Dijkstra + Pareto** (`RouteEngine.compute_pareto_routes`) runs 7 variants:
   `cheapest, fastest, balanced, cab_only, bus_only, metro_only, metro_plus_cab`.

5. **Serialization** — each route is summarised as a list of legs (already collapsing consecutive same-mode edges), a condensed path of location names, and totals (cost, time).

6. **Response**:
   ```json
   {
     "cheapest": {...}, "fastest": {...}, ...,
     "preferred": "balanced",
     "ml": { "used": true, "hits": 3436, "heuristic_hits": 1240,
             "backend": "lightgbm", "areas": ["Koramangala", ...] }
   }
   ```

7. **Browser**:
   - Renders the ML-status panel (green if `used`, amber otherwise).
   - Builds the tabs, populates the active route card (big time, ETA, mode pills, step list).
   - Draws A/B markers and intermediate dots on the Leaflet map.
   - Keeps the data in memory so tab clicks re-render instantly without another API call.

---

## Module reference

### `app.py`
Flask application factory and all HTTP endpoints.

- `/` — serves `index.html` with the list of location names (for autocomplete) and a JSON dictionary of `{name: [lat, lon]}` embedded as `window.LOCATION_COORDS` for the map.
- `/api/route` — the core POST endpoint (see above).
- `/book/uber`, `/book/bmtc`, `/book/metro` — build deep-link URLs and `redirect()` the user.

Also contains the in-memory `_graph_cache: Dict[(hour, weather), (graph, ml_snapshot)]`.

### `graph_builder.py`
`MultiLayerGraphBuilder` assembles the multi-modal graph:
- Nodes are `(location, mode)` pairs across `walk, auto, cab, bus, metro`.
- Edges connect locations within a per-mode distance cap (from `config.py`).
- BMTC GTFS stops/stop_times are integrated for bus edges with GTFS-derived base times where available.
- Metro edges use the hardcoded Purple/Green line sequences in `services/metro_graph_builder.py`.
- Each edge calls `time_engine.calculate_segment_time()` which in turn calls the traffic/weather models.

Result: an adjacency dict consumed by `RouteEngine`.

### `route_engine.py`
Dijkstra over the multi-layer graph. `compute_pareto_routes()` runs seven dijkstras with different weight/mode-filter combinations and returns the seven route objects. Each route object has a `path` (list of `(location, mode)` states), `edges` (with per-edge cost/time/description/mode), `total_cost`, `total_time`.

### `time_engine.py`
Pure function `calculate_segment_time(distance_km, mode, hour, weather, source, destination, …)`:
```
final_time = base × traffic_multiplier × weather_multiplier + fixed_delay
```
Calls `traffic_model.get_traffic_multiplier(...)` and `weather_model.get_weather_multiplier(...)`.

### `traffic_model.py`
Two-layer design:
1. **ML layer** — asks `services.traffic_ml.TrafficPredictor` for a Travel Time Index for the area.
2. **Heuristic layer** — hour-of-day curve (`base_time_of_day_multiplier`) + mode sensitivity + zone penalty.

Also publishes module-level hit counters (`ML_HIT_COUNT`, `HEURISTIC_COUNT`) and an `ml_summary()` helper that the API returns to the UI.

### `weather_model.py`
Per-mode multipliers for Clear / Light Rain / Rain / Heavy Rain. Walk is the most affected; metro barely.

### `cost_engine.py`
Fare model: `base_fare + per_km_rate × distance`, with optional surge from traffic/weather multipliers.

### `distance_engine.py`
Haversine great-circle distance.

### `gtfs_engine.py`
Parses GTFS `stops.txt`, `routes.txt`, `trips.txt`, `stop_times.txt`. Exposes a `normalize_station_name()` helper used by the place resolver.

### `data_loader.py`
Thin wrapper to read JSON/CSV files from `data/`. Handles missing files by returning empty containers rather than raising.

### `config.py`
Speeds, max walk distance, mode switch penalties, GTFS folder name.

### `services/place_resolver.py`
Maps user input → canonical location. Strategy: exact lower-case match → alias → normalized → CSV `places.csv`. Falls through to Nominatim via `services/geocoder.py` when everything else misses.

### `services/geocoder.py`
Polite Nominatim client for free geocoding fallback.

### `services/metro_graph_builder.py`
Adds the metro layer by hardcoding station sequences for the Purple and Green lines, then wiring them in.

### `services/traffic_ml.py`
ML predictor. Discussed in detail in [Machine-learning system](#machine-learning-system).

### `train_traffic_model.py`
Entry-point script to train both backends and save artifacts to `models/`.

---

## Data

All data lives under `data/`:

```
data/
├── Banglore_traffic_Dataset.csv    # Kaggle: preethamgouda/banglore-city-traffic-dataset
├── bmtc_gtfs/                      # Standard GTFS txt files for BMTC
│   ├── agency.txt
│   ├── routes.txt
│   ├── stops.txt
│   ├── trips.txt
│   └── stop_times.txt
├── metro/
│   └── metro dataset.kml           # Metro stations (OpenCity)
├── location_aliases.json           # e.g. "RV College" → "RV College of Engineering"
├── landmark_connectors.json        # Optional first/last-mile connectors
└── geocode_cache.json              # Nominatim cache (not actively used, present for future)
```

`locations.json` lives at the project root (not under `data/`) and contains ~75 Bengaluru hubs with `name`, `lat`, `lon`, and flags like `is_metro_station`, `is_bus_hub`.

### Traffic dataset schema (the ML input)

| Column                              | Type    | Role                                       |
| ----------------------------------- | ------- | ------------------------------------------ |
| `Date`                              | str     | Used to derive `dayofweek`, `month`, weekend flag |
| `Area Name`                         | str (8) | Categorical feature — one of 8 Bengaluru areas |
| `Road/Intersection Name`            | str     | Categorical feature                        |
| `Weather Conditions`                | str     | Categorical feature — Clear / Fog / Overcast / Rain / Windy |
| `Roadwork and Construction Activity`| str     | "Yes"/"No" → 0/1                           |
| **`Travel Time Index`**             | float   | **Target** (roughly 1.0 … 1.5)             |
| Traffic Volume, Average Speed, Congestion Level, … | various | Not used by the model (would leak) |

The 8 areas are **Electronic City, Hebbal, Indiranagar, Jayanagar, Koramangala, M.G. Road, Whitefield, Yeshwanthpur**. `AREA_ALIASES` in `services/traffic_ml.py` extends these with common synonyms and nearby-neighbourhood mappings (Silk Board → Koramangala, Airport → Hebbal, Majestic → M.G. Road, etc.).

---

## Machine-learning system

### Goal

Replace the static zone-penalty guess in `traffic_model.zone_penalty` with a learned Travel Time Index based on (area, road, day-of-week, month, weather, roadwork) — using real data.

### Two models, one interface

`services/traffic_ml.py` contains both training paths and a unified `TrafficPredictor` class.

#### 1. LightGBM (CPU)

- Model: `LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31)`.
- Categorical inputs label-encoded via sklearn `LabelEncoder`.
- Serialized with `joblib` as `traffic_lgbm.pkl`.

#### 2. PyTorch MLP on Apple Metal (MPS)

- Architecture: `Linear(in,128) → ReLU → Dropout(0.1) → Linear(128,64) → ReLU → Linear(64,1)`.
- Loss: `SmoothL1Loss`. Optimiser: `Adam(lr=1e-3)`. 120 epochs, batch size 128.
- Inputs standard-scaled (categorical encodings + numeric features both go through `StandardScaler`).
- Device auto-selection: `torch.backends.mps.is_available() → mps`, else CUDA, else CPU.
- Saved as `traffic_mps.pt` (state dict) + `traffic_mps_preproc.pkl` (encoders + scalers).

### Training script

`train_traffic_model.py`:

```bash
.venv/bin/python train_traffic_model.py
```

Outputs under `models/`:

```
models/
├── traffic_lgbm.pkl
├── traffic_lgbm_metrics.json
├── traffic_mps.pt
├── traffic_mps_preproc.pkl
├── traffic_mps_metrics.json
├── feature_importance.png       # bar chart of LightGBM feature importance
└── comparison.json              # combined metrics + which backend "won"
```

### Reference metrics (from the shipped training run)

| Metric | Baseline (mean) | LightGBM | PyTorch MPS |
| ------ | --------------- | -------- | ----------- |
| Test MAE | 0.1457 | **0.1208** | **0.1196** |
| Test R²  | — | 0.140 | 0.159 |
| Train time | — | 22.6s | 16.1s (on M2) |

Both models beat the constant-mean baseline by ~17%. On the M2 Air, the tiny MLP edged out LightGBM on both accuracy **and** training time.

### Inference flow

```
TrafficPredictor.multiplier_for_segment(hour, source, destination, weather)
  ↓ detect_area(source) or detect_area(destination)  # substring + alias match
  ↓ predict_tti(area, weather, day_of_week, month)   # LRU-cached
  ↓ returns (tti, matched_area)  OR  None
```

If `None`, `traffic_model.get_multiplier` falls back to its zone_penalty.

### Prediction cache

Keyed by `(backend, area, weather, day_of_week, month, roadwork_flag)`. Since only 8 × 5 × 7 × 12 × 2 = 6,720 combos exist, the cache fills up fast and inference per segment becomes O(1). Built specifically because a single request often needs the predictor thousands of times while building the graph.

### Graceful degradation

If `models/` is missing or corrupt:
1. `TrafficPredictor._load()` catches the error, sets `self._available = False`, prints a one-line warning.
2. Every call to `traffic_model.get_multiplier` then falls back to `zone_penalty` — the app still works.

### Choosing the backend at runtime

Environment variable:

```bash
# default — LightGBM
.venv/bin/python app.py

# MPS variant
TRAFFIC_MODEL_TYPE=mps_nn .venv/bin/python app.py
```

---

## API reference

### `GET /`

Renders `index.html`. Template context:

| Var                    | Shape                        | Purpose                                |
| ---------------------- | ---------------------------- | -------------------------------------- |
| `locations`            | `list[str]`                  | Populates the autocomplete `<datalist>` |
| `location_coords_json` | `str` (JSON)                 | Embedded as `window.LOCATION_COORDS` for the map |

### `POST /api/route`

Request body:

```json
{
  "source": "Koramangala",
  "destination": "Whitefield",
  "preference": "balanced",
  "weather": "Rain",
  "hour": 18
}
```

Valid `preference`: `cheapest` / `fastest` / `balanced`.
Valid `weather`: `Clear` / `Light Rain` / `Rain` / `Heavy Rain`.
`hour`: integer 0–23.

Successful response:

```json
{
  "cheapest":       { "label": "...", "total_time": 75.3, "total_cost": 68, "condensed_path": [...], "edges": [...] },
  "fastest":        { ... },
  "balanced":       { ... },
  "cab_only":       { ... },
  "bus_only":       { ... },
  "metro_only":     { ... },
  "metro_plus_cab": { ... },
  "preferred":      "balanced",
  "ml": {
    "used":            true,
    "hits":            3436,
    "heuristic_hits":  1240,
    "backend":         "lightgbm",
    "areas":           ["Koramangala", "Whitefield", "M.G. Road", ...]
  }
}
```

A single route variant shape:

| Field            | Type                | Meaning |
| ---------------- | ------------------- | ------- |
| `label`          | `str`               | Display name |
| `condensed_path` | `list[str]`         | Sequence of location names, de-duplicated across mode switches |
| `edges`          | `list[dict]`        | Legs: `{from, to, description, time_min, cost}` |
| `total_cost`     | `float`             | Rupees |
| `total_time`     | `float`             | Minutes |

### `GET /book/uber`, `/book/bmtc`, `/book/metro`

Query params: `source`, `destination` (must match locations known to the app).
Returns a `302` redirect to Uber mobile-web (with lat/lon deep links) or Google Maps transit directions.

---

## Frontend

### Layout

```
┌──────────────────────────────────────────────────────────────────┐
│  App bar: logo · RouteCraft · tagline                            │
├────────────────────────────────┬─────────────────────────────────┤
│                                │                                 │
│   Sidebar (420px)              │          Map (Leaflet)          │
│                                │                                 │
│   ┌────────────────────────┐   │   ┌────────────────────────┐    │
│   │ Search panel           │   │   │                        │    │
│   │   From [green pin]     │   │   │      ⓐ ────── ⓑ       │    │
│   │   To   [red pin]       │   │   │                        │    │
│   │   Preference           │   │   │                        │    │
│   │   Weather              │   │   │                        │    │
│   │   Hour                 │   │   │                        │    │
│   │   [Find routes]        │   │   └────────────────────────┘    │
│   └────────────────────────┘   │   ┌────────────────────────┐    │
│   ┌────────────────────────┐   │   │ Time · Cost · Stops     │    │
│   │ ML status card         │   │   │ Balanced  Fastest  …    │    │
│   └────────────────────────┘   │   └────────────────────────┘    │
│   ┌────────────────────────┐   │                                 │
│   │ Results panel          │   │                                 │
│   │   Tabs                 │   │                                 │
│   │   Active route         │   │                                 │
│   │     Time · ETA · Cost  │   │                                 │
│   │     Mode pills         │   │                                 │
│   │     Step list          │   │                                 │
│   │   Book row             │   │                                 │
│   └────────────────────────┘   │                                 │
└────────────────────────────────┴─────────────────────────────────┘
```

### Tabs and route switching

After a search, both the sidebar tabs and the floating **route switcher** on the map are built from `availableRoutes(data)` (filtering out variants without a path). Clicking any tab or pill calls `selectRoute(key)`, which re-renders the active route card on the left and the map markers on the right — in the same frame, no network call.

### ETA calculation

`etaString(startHour, totalMin)` adds `totalMin` to the user's chosen start hour, wraps past midnight, and formats to the browser's locale:

```
etaString(18, 45) → "6:45 PM"
```

### Mode detection

Every leg's mode is inferred from its description string (`"cab from X to Y"` → `cab`). Colors and icons are looked up in `MODE_COLORS` / `MODE_LABELS` / `ICON` tables in `static/app.js`.

### Map

- **Tiles**: `https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png` — free, with proper attribution.
- **Pins**: two `L.divIcon` teardrops — green "A" for the start, red "B" for the end. Tip anchored to the actual coordinate.
- **Intermediate hubs**: small blue `L.circleMarker`s with tooltips.
- **Fit bounds**: after each render, the map calls `fitBounds` with 60px padding so the whole route is always on-screen.
- No polylines — just markers. (Road-following polylines were trialled and removed per user feedback.)

### No framework, no bundler

All interactivity is plain ES2020 functions in `static/app.js` hooked up with `addEventListener`. No JSX, no React, no build step. Leaflet + the page itself loads under 200 KB.

---

## Project structure

```
miniProjectFile/
├── app.py                              # Flask app + routes
├── main.py                             # Tiny CLI entry for smoke testing the engine
├── train_traffic_model.py              # Trains both ML backends
├── graph_builder.py                    # MultiLayerGraphBuilder
├── route_engine.py                     # Dijkstra + pareto route variants
├── time_engine.py                      # calculate_segment_time
├── traffic_model.py                    # Heuristic + ML layer, hit counters
├── weather_model.py                    # Per-mode weather multipliers
├── cost_engine.py                      # Fares
├── distance_engine.py                  # Haversine
├── gtfs_engine.py                      # GTFS parsing
├── data_loader.py                      # File I/O helpers
├── config.py                           # Speeds + constants
├── locations.json                      # 75-odd Bengaluru hubs with lat/lon
├── requirements.txt                    # Pinned deps
│
├── data/
│   ├── Banglore_traffic_Dataset.csv
│   ├── bmtc_gtfs/ (stops, routes, trips, stop_times, agency)
│   ├── metro/metro dataset.kml
│   ├── location_aliases.json
│   ├── landmark_connectors.json
│   └── geocode_cache.json
│
├── models/                             # Created by train_traffic_model.py
│   ├── traffic_lgbm.pkl
│   ├── traffic_lgbm_metrics.json
│   ├── traffic_mps.pt
│   ├── traffic_mps_preproc.pkl
│   ├── traffic_mps_metrics.json
│   ├── comparison.json
│   └── feature_importance.png
│
├── services/
│   ├── traffic_ml.py                   # The ML module
│   ├── place_resolver.py
│   ├── geocoder.py
│   ├── metro_graph_builder.py
│   ├── metro_parser.py
│   ├── last_mile_builder.py
│   └── nearest_node_finder.py
│
├── static/
│   ├── styles.css                      # Full light-theme stylesheet
│   └── app.js                          # All frontend logic
│
├── templates/
│   └── index.html                      # Sidebar + map layout
│
└── .venv/                              # Project virtualenv (not committed)
```

---

## Setup from scratch

### 1. Clone / copy the project

```bash
cd ~/Desktop/miniProjectFile/miniProjectFile
```

### 2. Create a virtual environment

Homebrew Python on macOS 14+ blocks system-wide `pip install`, so a venv is required:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pulls in: Flask, pandas, numpy, scikit-learn, lightgbm, joblib, torch, matplotlib, kaggle.

### 3. Download the traffic dataset

Put your Kaggle API token at `~/.kaggle/kaggle.json` (chmod 600), then:

```bash
.venv/bin/kaggle datasets download -d preethamgouda/banglore-city-traffic-dataset -p data/ --unzip
```

You should now have `data/Banglore_traffic_Dataset.csv`.

### 4. Train the models (optional but recommended)

```bash
.venv/bin/python train_traffic_model.py
```

About 40s total on an M2 (22s LightGBM + 16s PyTorch MPS). Artifacts land under `models/`.

---

## Running the app

```bash
.venv/bin/python app.py
# → http://127.0.0.1:5000
```

With the Metal/MPS backend:

```bash
TRAFFIC_MODEL_TYPE=mps_nn .venv/bin/python app.py
```

### First request is cold

The graph is built on demand per `(hour, weather)` combo and cached. First request for a new combo takes ~15–20s; every request afterward for the same combo is ~15ms. Pre-warm a few combos up front if you want instant demos:

```bash
for c in '"hour":9,"weather":"Clear"' '"hour":18,"weather":"Rain"'; do
  curl -s -X POST http://127.0.0.1:5000/api/route \
    -H "Content-Type: application/json" \
    -d "{\"source\":\"Koramangala\",\"destination\":\"Whitefield\",\"preference\":\"balanced\",${c}}" > /dev/null
done
```

---

## Training / retraining the ML model

To retrain after changing features, code, or dataset:

```bash
.venv/bin/python train_traffic_model.py
```

Optional flags:

```bash
.venv/bin/python train_traffic_model.py --csv data/Banglore_traffic_Dataset.csv --epochs 200
```

`models/comparison.json` summarises both runs and picks the winning backend by test MAE.

---

## Performance notes

| Operation                          | Cost          |
| ---------------------------------- | ------------- |
| First `/api/route` for a new `(hour, weather)` | ~15–20 s (graph build) |
| Repeat `/api/route` for same combo | ~15 ms (cache hit) |
| LightGBM single-TTI prediction     | ~1 ms after cache warmup |
| MPS NN single-TTI prediction       | ~2 ms after cache warmup |
| Graph build without ML (heuristic) | ~18 s (dominated by edge enumeration, not ML) |
| ML segments per graph build        | ~3,400 hits + ~1,200 heuristic fallbacks |

Headline: the graph is the bottleneck, not the ML. ML adds <1 s overall thanks to the prediction cache.

---

## Known limitations

- **Coverage**: the ML model only outputs predictions for 8 Bengaluru areas. Routes that don't touch any of them fall back to the heuristic (and the UI shows the amber "Heuristic model" card).
- **Daily granularity**: the dataset is daily, not hourly, so the ML TTI represents an area's typical congestion; the hour-of-day curve is still supplied by the heuristic.
- **GTFS freshness**: the BMTC GTFS here is a snapshot. Schedules drift.
- **Metro routes**: the Purple/Green line sequences are hardcoded in `services/metro_graph_builder.py`; new lines need manual additions.
- **No auth**: the app is open. Fine for local demos; not production.
- **Debug mode**: `app.py` runs Flask with `debug=True`. For public deployment, gate this behind an env var and front with Gunicorn.

---

## Talking points for the project report

- **Problem statement**: hard-coded traffic multipliers don't reflect real congestion patterns. Replace them with a learned model driven by real city data, while keeping the existing engine and fallback behaviour intact.
- **Dataset**: Bangalore Traffic Pulse, 8,936 rows × 16 cols, 2022-01 → 2024-08. Target: Travel Time Index.
- **Approach**: two-layer model — ML for area/day-level congestion, heuristic for hour-of-day curve.
- **Backends**: LightGBM (gradient boosting, CPU) and a small PyTorch MLP trained on Apple Metal (MPS) GPU. Both share the same preprocessing.
- **Results**:
  - Baseline (predict mean): MAE 0.1457.
  - LightGBM: MAE **0.1208** (~17% improvement).
  - PyTorch MPS NN: MAE **0.1196** (~18% improvement; also faster to train on an M2).
- **Feature importance** (LightGBM): `month` → `dayofweek` → `Road` → `Weather` → `Area` → `roadwork` → `is_weekend`. Temporal signal dominates, which matches intuition for daily-aggregated traffic.
- **Engineering contributions**:
  - Prediction cache (eliminates 90%+ of the hot-path model calls).
  - Graph cache (cold→warm 20s→15ms).
  - Graceful fallback to heuristic when the model is absent or the area isn't trained.
  - Area alias table (`MG Road` → `M.G. Road`, `Silk Board` → `Koramangala`, …) bridges the dataset's 8 areas to our 75 hubs.
- **UI contributions**: Google-Maps-style sidebar + full-height map, tabs for route variants, live ML status panel showing which backend is active, per-leg step list with mode icons.

---

## Future work

- Train on per-hour traffic data when available (e.g. derived from GTFS-realtime feeds).
- Expand the trained-area set beyond 8.
- Add a learn-to-rank model on top of the seven variants once user click-throughs are logged.
- Replace the custom Dijkstra with `networkx` for readability.
- Pre-compute all-pairs shortest paths for fixed `(hour, weather)` buckets.
- WSGI deployment with Gunicorn + Nginx, env-based config, unit tests.
- Road-following polylines via OSRM (a prototype was built and reverted; remains a one-flag switch to re-enable).

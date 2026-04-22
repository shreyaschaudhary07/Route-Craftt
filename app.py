import json
from typing import Any, Dict, Tuple, List

from flask import Flask, jsonify, render_template, request, redirect
from urllib.parse import quote_plus

from data_loader import DataLoader
from cost_engine import CostEngine
from distance_engine import DistanceEngine
from gtfs_engine import normalize_station_name
from graph_builder import MultiLayerGraphBuilder
from route_engine import RouteEngine
from services.place_resolver import PlaceResolver, ResolvedInput
from services.geocoder import NominatimGeocoder
import traffic_model as _traffic_model


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")

    data_loader = DataLoader(base_dir=".")
    geocoder = NominatimGeocoder()
    locations = data_loader.load_locations()
    _graph_cache: Dict[Tuple[int, str], Any] = {}
    name_to_coord: Dict[str, Tuple[float, float]] = {
        loc["name"]: (loc["lat"], (loc["lon"])) for loc in locations
    }
    # Case-insensitive lookup for location names.
    lower_name_lookup: Dict[str, str] = {
        loc["name"].lower(): loc["name"] for loc in locations
    }
    # Alias and normalized-name lookup (for inputs like "RV College", "Airport").
    alias_map = data_loader.load_aliases()
    normalized_lookup: Dict[str, str] = {}
    for loc in locations:
        norm = normalize_station_name(loc["name"])
        normalized_lookup.setdefault(norm, loc["name"])

    @app.route("/")
    def index() -> Any:
        # Pass location names + coords to the frontend for dropdowns and map.
        location_names = [loc["name"] for loc in locations]
        location_coords = {loc["name"]: [loc["lat"], loc["lon"]] for loc in locations}
        return render_template(
            "index.html",
            locations=location_names,
            location_coords_json=json.dumps(location_coords),
        )

    @app.route("/api/route", methods=["POST"])
    def api_route() -> Any:
        _traffic_model.reset_ml_state()
        payload: Dict[str, Any] = request.get_json(force=True)
        raw_source = (payload.get("source") or "").strip()
        raw_destination = (payload.get("destination") or "").strip()

        resolver = PlaceResolver(locations=locations, alias_map=alias_map, base_dir=".")
        resolved_source = resolver.resolve(raw_source)
        resolved_destination = resolver.resolve(raw_destination)
        # Free fallback geocoding when input is not in local datasets.
        if resolved_source is None:
            coords = geocoder.geocode(raw_source)
            if coords is not None:
                resolved_source = ResolvedInput(
                    kind="place",
                    name=raw_source,
                    lat=coords[0],
                    lon=coords[1],
                    place_type="geocoded",
                )
        if resolved_destination is None:
            coords = geocoder.geocode(raw_destination)
            if coords is not None:
                resolved_destination = ResolvedInput(
                    kind="place",
                    name=raw_destination,
                    lat=coords[0],
                    lon=coords[1],
                    place_type="geocoded",
                )
        if resolved_source is None or resolved_destination is None:
            return jsonify({"error": "Unknown source or destination (local + geocoder fallback failed)"}), 400

        preference = payload.get("preference", "balanced").lower()
        distance_engine = DistanceEngine()
        cost_engine = CostEngine()

        def get_coord(resolved) -> Tuple[float, float] | None:
            if resolved.kind == "transport":
                return name_to_coord.get(resolved.name)
            if resolved.lat is None or resolved.lon is None:
                return None
            return float(resolved.lat), float(resolved.lon)

        src_coord = get_coord(resolved_source)
        dst_coord = get_coord(resolved_destination)
        if src_coord is None or dst_coord is None:
            return jsonify({"error": "Missing coordinates for source or destination"}), 400

        source = resolved_source.name
        destination = resolved_destination.name
        dist_km = distance_engine.haversine(src_coord, dst_coord)

        WALK_SPEED_KMPH = 5.0
        AUTO_SPEED_KMPH = 22.0
        CAB_SPEED_KMPH = 35.0
        WALK_ONLY_IF_UNDER_MIN = 7.0

        def minutes_for(distance: float, speed: float) -> float:
            return (distance / max(speed, 1e-3)) * 60.0

        def make_route(label: str, leg_items: List[Dict[str, Any]], condensed_path: List[str]) -> Dict[str, Any]:
            total_time = sum(float(x["time_min"]) for x in leg_items)
            total_cost = sum(float(x["cost"]) for x in leg_items)
            return {
                "label": label,
                "path": condensed_path,
                "condensed_path": condensed_path,
                "modes": [str(x.get("mode", "")) for x in leg_items],
                "edges": [
                    {
                        "from": x["from"],
                        "to": x["to"],
                        "description": x["description"],
                        "time_min": round(float(x["time_min"]), 1),
                        "cost": round(float(x["cost"]), 1),
                    }
                    for x in leg_items
                ],
                "total_cost": round(total_cost, 1),
                "total_time": round(total_time, 1),
            }

        def make_zero_route(label: str, at_name: str) -> Dict[str, Any]:
            return {
                "label": label,
                "path": [at_name],
                "condensed_path": [at_name],
                "modes": ["walk"],
                "edges": [],
                "total_cost": 0.0,
                "total_time": 0.0,
            }

        def empty_route(label: str) -> Dict[str, Any]:
            return {
                "label": label,
                "path": [],
                "condensed_path": [],
                "modes": [],
                "edges": [],
                "total_cost": None,
                "total_time": None,
            }

        def _condense_path(path: List[Tuple[str, str]]) -> List[str]:
            out: List[str] = []
            last_loc: str | None = None
            for loc, _mode in path:
                if loc != last_loc:
                    out.append(loc)
                    last_loc = loc
            return out

        def _summarize_edges(result) -> Tuple[List[Dict[str, Any]], List[str]]:
            if not result.path:
                return [], []

            summarized: List[Dict[str, Any]] = []
            display_path: List[str] = [result.path[0][0]]

            for i, edge in enumerate(result.edges):
                from_state = result.path[i]
                to_state = result.path[i + 1]
                from_loc, from_mode = from_state
                to_loc, to_mode = to_state
                is_switch = from_loc == to_loc and from_mode != to_mode
                mode = edge.mode or to_mode

                # Skip mode-switch steps and any same-location edges.
                # These are internal graph mechanics and should not appear in UI.
                if is_switch or from_loc == to_loc:
                    continue

                if summarized:
                    prev = summarized[-1]
                    can_merge = (
                        not is_switch
                        and prev.get("mode") == mode
                        and not prev.get("is_switch", False)
                    )
                    if can_merge:
                        prev["to"] = f"{to_loc} ({to_mode})"
                        prev["time_min"] = round(float(prev["time_min"]) + edge.time_min, 1)
                        # Accumulate exact distance to compute true stepped fare
                        prev_dist = prev.get("distance_km", 0.0) + edge.distance_km
                        prev["distance_km"] = prev_dist
                        # Calculate exact leg cost
                        prev["cost"] = cost_engine.leg_cost(mode, prev_dist, traffic_mult=edge.traffic_multiplier, weather_mult=edge.weather_multiplier)
                        prev["to_loc"] = to_loc
                        prev["description"] = f"{mode} from {prev['from_loc']} to {to_loc}"
                        continue

                summarized.append(
                    {
                        "from": f"{from_loc} ({from_mode})",
                        "to": f"{to_loc} ({to_mode})",
                        "from_loc": from_loc,
                        "to_loc": to_loc,
                        "mode": mode,
                        "is_switch": is_switch,
                        "description": edge.description,
                        "time_min": round(edge.time_min, 1),
                        "distance_km": edge.distance_km,
                        "cost": cost_engine.leg_cost(mode, edge.distance_km, traffic_mult=edge.traffic_multiplier, weather_mult=edge.weather_multiplier),
                    }
                )
                if display_path[-1] != to_loc:
                    display_path.append(to_loc)

            display_path = [result.path[0][0]]
            for item in summarized:
                to_loc = str(item.get("to_loc") or "")
                if to_loc and display_path[-1] != to_loc:
                    display_path.append(to_loc)

            for item in summarized:
                item.pop("from_loc", None)
                item.pop("to_loc", None)
                item.pop("mode", None)
                item.pop("is_switch", None)

            return summarized, display_path

        def serialize(result, label: str) -> Dict[str, Any]:
            if result is None:
                return empty_route(label)
                
            if round(result.total_time) == 0:
                _modes = [state[1] for state in result.path]
                if "cab" in _modes:
                    return empty_route(label)
                    
            path_locations = [f"{loc} ({mode})" for (loc, mode) in result.path]
            modes = [state[1] for state in result.path]
            edges, condensed_display_path = _summarize_edges(result)
            total_cost = sum(e["cost"] for e in edges)
            return {
                "label": label,
                "path": path_locations,
                "condensed_path": condensed_display_path or _condense_path(result.path),
                "modes": modes,
                "edges": edges,
                "total_cost": round(total_cost, 1),
                "total_time": round(result.total_time, 1),
            }

        # Same source/destination: never show fake "cab X→X" steps.
        if source.strip().lower() == destination.strip().lower():
            preferred_key = {
                "cheapest": "cheapest",
                "fastest": "fastest",
                "balanced": "balanced",
            }.get(preference, "balanced")
            z = make_zero_route("Already at destination", source)
            return jsonify(
                {
                    "cheapest": z,
                    "fastest": z,
                    "balanced": z,
                    "cab_only": empty_route("Cab Only"),
                    "metro_only": empty_route("Metro Only"),
                    "metro_plus_cab": empty_route("Metro + Cab"),
                    "bus_only": empty_route("BMTC Bus Only"),
                    "preferred": preferred_key,
                    "ml": _traffic_model.ml_summary(),
                }
            )

        walk_time = minutes_for(dist_km, WALK_SPEED_KMPH)
        if walk_time < WALK_ONLY_IF_UNDER_MIN:
            preferred_key = {
                "cheapest": "cheapest",
                "fastest": "fastest",
                "balanced": "balanced",
            }.get(preference, "balanced")
            leg_item = {
                "from": source,
                "to": destination,
                "description": f"walk from {source} to {destination}",
                "time_min": walk_time,
                "cost": 0.0,
                "mode": "walk"
            }
            w_route = make_route("Walk", [leg_item], [source, destination])
            return jsonify(
                {
                    "cheapest": dict(w_route, label="Cheapest Route"),
                    "fastest": dict(w_route, label="Fastest Route"),
                    "balanced": dict(w_route, label="Balanced Route"),
                    "cab_only": empty_route("Cab Only"),
                    "metro_only": empty_route("Metro Only"),
                    "metro_plus_cab": empty_route("Metro + Cab"),
                    "bus_only": empty_route("BMTC Bus Only"),
                    "preferred": preferred_key,
                    "ml": _traffic_model.ml_summary(),
                }
            )

        # Always build/fetch graph
        hour = int(payload.get("hour", 9))
        weather = payload.get("weather", "Clear")
        cache_key = (hour, weather)
        cached = _graph_cache.get(cache_key)
        if cached is None:
            graph_builder = MultiLayerGraphBuilder(locations)
            graph = graph_builder.build_graph(hour=hour, weather=weather)
            ml_snapshot = _traffic_model.ml_summary()
            _graph_cache[cache_key] = (graph, ml_snapshot)
        else:
            graph, ml_snapshot = cached

        dynamic_edges = {}
        if resolved_source.kind == "place" or resolved_destination.kind == "place":
            from services.last_mile_builder import LastMileBuilder
            temp_coord_map = dict(name_to_coord)
            if resolved_source.kind == "place":
                temp_coord_map[source] = src_coord
            if resolved_destination.kind == "place":
                temp_coord_map[destination] = dst_coord
                
            lmb = LastMileBuilder(temp_coord_map)
            transport_locs = list(temp_coord_map.keys())
            
            if resolved_source.kind == "place":
                lmb.connect_place_to_transport(
                    dynamic_edges,
                    place_name=source,
                    place_coord=src_coord,
                    transport_locs=transport_locs,
                )
            if resolved_destination.kind == "place":
                lmb.connect_place_to_transport(
                    dynamic_edges,
                    place_name=destination,
                    place_coord=dst_coord,
                    transport_locs=transport_locs,
                )

        engine = RouteEngine(graph, dynamic_edges)
        routes = engine.compute_pareto_routes(source, destination)

        # Select preferred route to highlight on UI (still return all)
        preferred_key = {
            "cheapest": "cheapest",
            "fastest": "fastest",
            "balanced": "balanced",
        }.get(preference, "balanced")

        is_heavy_rain = (weather == "Heavy Rain")
        is_peak_hour = (7 <= hour <= 10) or (16 <= hour <= 19)
        
        if is_heavy_rain and is_peak_hour:
            fastest_route = routes["fastest"]
        else:
            fastest_route = routes.get("cab_only") or routes["fastest"]

        response = {
            "cheapest": serialize(routes["cheapest"], "Cheapest Route"),
            "fastest": serialize(fastest_route, "Fastest Route"),
            "balanced": serialize(routes["balanced"], "Balanced Route"),
            "cab_only": serialize(routes["cab_only"], "Cab Only"),
            "metro_only": serialize(routes["metro_only"], "Metro Only"),
            "metro_plus_cab": serialize(routes["metro_plus_cab"], "Metro + Cab"),
            "bus_only": serialize(routes["bus_only"], "BMTC Bus Only"),
            "preferred": preferred_key,
            "ml": ml_snapshot,
        }
        return jsonify(response)

    @app.route("/book/uber")
    def book_uber() -> Any:
        """
        Redirect the user to the Uber mobile web booking URL with
        pickup and drop-off coordinates filled in.
        """
        raw_source = (request.args.get("source") or "").strip()
        raw_destination = (request.args.get("destination") or "").strip()
        source = lower_name_lookup.get(raw_source.lower())
        destination = lower_name_lookup.get(raw_destination.lower())
        if not source or not destination or source not in name_to_coord or destination not in name_to_coord:
            return "Invalid source or destination", 400

        (lat1, lon1) = name_to_coord[source]
        (lat2, lon2) = name_to_coord[destination]
        uber_url = (
            "https://m.uber.com/ul/?action=setPickup"
            f"&pickup[latitude]={lat1}&pickup[longitude]={lon1}"
            f"&dropoff[latitude]={lat2}&dropoff[longitude]={lon2}"
            f"&pickup[formatted_address]={quote_plus(source)}"
            f"&dropoff[formatted_address]={quote_plus(destination)}"
        )
        return redirect(uber_url)

    @app.route("/book/metro")
    def book_metro() -> Any:
        """
        Redirect the user to Google Maps with transit directions for metro.
        In practice, both metro and BMTC share the same transit URL format.
        """
        raw_source = (request.args.get("source") or "").strip()
        raw_destination = (request.args.get("destination") or "").strip()
        source = lower_name_lookup.get(raw_source.lower())
        destination = lower_name_lookup.get(raw_destination.lower())
        if not source or not destination or source not in name_to_coord or destination not in name_to_coord:
            return "Invalid source or destination", 400

        (lat1, lon1) = name_to_coord[source]
        (lat2, lon2) = name_to_coord[destination]
        origin_q = quote_plus(f"{lat1},{lon1}")
        dest_q = quote_plus(f"{lat2},{lon2}")
        maps_url = (
            "https://www.google.com/maps/dir/?api=1"
            f"&origin={origin_q}&destination={dest_q}&travelmode=transit"
        )
        return redirect(maps_url)

    @app.route("/book/bmtc")
    def book_bmtc() -> Any:
        """
        Redirect the user to Google Maps transit directions, representing BMTC bus routing.
        """
        raw_source = (request.args.get("source") or "").strip()
        raw_destination = (request.args.get("destination") or "").strip()
        source = lower_name_lookup.get(raw_source.lower())
        destination = lower_name_lookup.get(raw_destination.lower())
        if not source or not destination or source not in name_to_coord or destination not in name_to_coord:
            return "Invalid source or destination", 400

        (lat1, lon1) = name_to_coord[source]
        (lat2, lon2) = name_to_coord[destination]
        origin_q = quote_plus(f"{lat1},{lon1}")
        dest_q = quote_plus(f"{lat2},{lon2}")
        maps_url = (
            "https://www.google.com/maps/dir/?api=1"
            f"&origin={origin_q}&destination={dest_q}&travelmode=transit"
        )
        return redirect(maps_url)

    return app


if __name__ == "__main__":
    # For development use only. In production, use a WSGI server.
    app = create_app()
    app.run(debug=True, use_reloader=True)


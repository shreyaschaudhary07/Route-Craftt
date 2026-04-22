import urllib.request, json

def test(weather, hour):
    payload = json.dumps({
        "source": "Majestic",
        "destination": "Electronic City",
        "preference": "balanced",
        "weather": weather,
        "hour": hour
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:5000/api/route",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req)
    d = json.loads(resp.read())
    b = d["balanced"]
    f = d["fastest"]
    c = d["cheapest"]
    print(f"Weather={weather:12s}  Hour={hour:2d}  |  "
          f"Balanced: {b['total_time']:5.1f}min  Rs{b['total_cost']:5.0f}  |  "
          f"Fastest: {f['total_time']:5.1f}min  Rs{f['total_cost']:5.0f}  |  "
          f"Cheapest: {c['total_time']:5.1f}min  Rs{c['total_cost']:5.0f}")

print("=" * 120)
print("TESTING TRAFFIC (HOUR) IMPACT — Clear weather, different hours")
print("=" * 120)
test("Clear", 3)   # Night - minimal traffic
test("Clear", 7)   # Morning peak start
test("Clear", 9)   # AM peak core
test("Clear", 13)  # Midday moderate
test("Clear", 18)  # Evening peak (worst)
test("Clear", 22)  # Late night

print()
print("=" * 120)
print("TESTING WEATHER IMPACT — Hour 9 (peak), different weather")
print("=" * 120)
test("Clear", 9)
test("Light Rain", 9)
test("Rain", 9)
test("Heavy Rain", 9)

print()
print("=" * 120)
print("TESTING COMBINED — Heavy Rain + Evening Peak vs Clear + Night")
print("=" * 120)
test("Clear", 3)
test("Heavy Rain", 18)

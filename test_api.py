import urllib.request
import json
import urllib.error

data = json.dumps({"source": "RV College of Engineering", "destination": "Kempegowda International Airport (BLR)", "preference": "cheapest", "weather": "Clear", "hour": 9}).encode('utf-8')
req = urllib.request.Request('http://127.0.0.1:5000/api/route', data=data, headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(req) as response:
        body = response.read()
        res = json.loads(body)
        print("CHEAPEST:")
        c = res.get("cheapest", {})
        print(f"Cost: {c.get('total_cost')}")
        print(f"Time: {c.get('total_time')}")
        print(f"Modes: {c.get('modes')}")
        for e in c.get('edges', []):
            print(f"  {e['description']} ({e['time_min']}m, {e['cost']}rs)")
        
        print("\nBALANCED:")
        c = res.get("balanced", {})
        print(f"Cost: {c.get('total_cost')}")
        print(f"Time: {c.get('total_time')}")
        print(f"Modes: {c.get('modes')}")
        for e in c.get('edges', []):
            print(f"  {e['description']} ({e['time_min']}m, {e['cost']}rs)")
            
except urllib.error.HTTPError as e:
    print(e)
    print(e.read())

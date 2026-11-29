"""Забирает из SonarQube всё, что он нашёл в проекте, и складывает в один JSON."""
import base64
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

HOST, TOKEN, PROJECT, OUT = sys.argv[1:5]
AUTH = "Basic " + base64.b64encode(f"{TOKEN}:".encode()).decode()


def get(path: str, **params):
    url = f"{HOST}{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Authorization": AUTH})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"error": e.code, "url": url, "body": e.read().decode("utf-8", "replace")[:500]}


result = {}
try:
    request = urllib.request.Request(f"{HOST}/api/server/version", headers={"Authorization": AUTH})
    result["version"] = urllib.request.urlopen(request, timeout=30).read().decode()
except Exception as e:            # версия - справочная строка, без неё можно обойтись
    result["version"] = f"не получена: {e}"

issues = get("/api/issues/search", components=PROJECT, ps=500, additionalFields="_all")
if "error" in issues:             # в старых версиях параметр называется иначе
    issues = get("/api/issues/search", componentKeys=PROJECT, ps=500, additionalFields="_all")
hotspots = get("/api/hotspots/search", project=PROJECT, ps=500)
if "error" in hotspots:
    hotspots = get("/api/hotspots/search", projectKey=PROJECT, ps=500)
result["issues"], result["hotspots"] = issues, hotspots

details = {}
for h in hotspots.get("hotspots", []):
    details[h["key"]] = get("/api/hotspots/show", hotspot=h["key"])
result["hotspot_details"] = details

keys = {i["rule"] for i in issues.get("issues", [])} | {d.get("rule", {}).get("key") for d in details.values()} - {None}
result["rules"] = {key: get("/api/rules/show", key=key) for key in sorted(keys)}
result["measures"] = get("/api/measures/component", component=PROJECT,
                         metricKeys="ncloc,bugs,vulnerabilities,code_smells,security_hotspots,files")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("замечаний:", len(issues.get("issues", [])), "| мест, требующих проверки безопасности:", len(hotspots.get("hotspots", [])))

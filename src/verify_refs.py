"""Verify every reference against Crossref before it goes in the paper."""
import json
import urllib.parse
import urllib.request

QUERIES = [
    "Check-all-that-apply questions Influence of attribute order on sensory product characterization Ares Jaeger",
    "Random forests Breiman Machine Learning 2001",
    "Scikit-learn Machine Learning in Python Pedregosa",
    "Titratable Acidity Perceived Sourness and Liking of Acidity in Drip Brewed Coffee Batali",
    "Effects of brew strength brew yield and roast on the sensory quality of drip brewed coffee Frost",
    "A new Coffee Brewing Control Chart relating sensory properties and consumer liking Guinard",
    "Consumer preferences for black coffee are spread over a wide range of brew strengths Cotter",
    "Brew temperature at fixed brew strength and extraction has little impact sensory profile drip brew coffee",
    "Impact of beverage temperature on consumer preferences for black coffee Ristenpart",
    "AI-driven prediction of consumer liking of coffee from sensory data",
    "All models are wrong but many are useful permutation importance conditional variable importance random forest",
]

for q in QUERIES:
    url = ("https://api.crossref.org/works?rows=1&select=title,author,container-title,"
           "volume,issue,page,DOI,issued&query.bibliographic="
           + urllib.parse.quote(q))
    req = urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0 (mailto:student@example.edu)"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=30))["message"]["items"][0]
    except Exception as e:
        print(f"!! {q[:55]}: {e}\n")
        continue
    au = d.get("author", [])
    names = ", ".join(f"{a.get('given','')} {a.get('family','')}".strip() for a in au[:6])
    print(f"Q : {q[:60]}")
    print(f"T : {d.get('title',[''])[0]}")
    print(f"A : {names}{' et al.' if len(au) > 6 else ''}")
    print(f"J : {(d.get('container-title') or [''])[0]}  vol {d.get('volume')} "
          f"no {d.get('issue')} pp {d.get('page')} "
          f"({d.get('issued',{}).get('date-parts',[['?']])[0][0]})")
    print(f"D : {d.get('DOI')}\n")

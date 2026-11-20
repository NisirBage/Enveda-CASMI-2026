"""exp15 post-hoc leaderboard consistency check (allowed by config.json 'leaderboard_use'; not used for any design or selection).
Predicted public-LB differences vs sub002 under three stated proximity profiles for the hidden class-2 / unreached molecules
(all at P100, all at P070, all at P050 of population A), with exp14's shares (class 1 0.16, COCONUT class 2 0.25, unreached 0.57,
PubChem-only 0) and exp14's np_class1 class-1 costs (not stratified here). Noise: exp14's paired SD at n = 150.
Writes experiments/exp15/posthoc_lb_check.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "results.json")))["results"]
e14 = json.load(open(os.path.join(HERE, "..", "exp14", "results.json")))
m14 = e14["mrr_by_set_and_system"]["np_class1"]
c1, c2c, cu = 0.16, 0.25, 0.57
cost1 = {s: m14[s] - m14["sub002"] for s in ("sub003", "sub004")}
obs = {"sub003": 0.225 - 0.237, "sub004": 0.235 - 0.237}
sd = {"sub003": e14["paired_noise_sd_of_delta"]["sub003 n_public=150"], "sub004": e14["paired_noise_sd_of_delta"]["sub004 n_public=150"]}
out = {"assumptions": {"shares": {"class1": c1, "coconut_class2": c2c, "unreached": cu, "pubchem_only": 0.0},
                       "class1_cost_source": "exp14 np_class1", "noise_sd_n150": sd}, "profiles": {}}
for prof in ("P100", "P070", "P050"):
    row = {}
    for s in ("sub003", "sub004"):
        d2 = r[f"A_np/{prof}/C2"][s]["gain_vs_sub002"]
        d3 = r[f"A_np/{prof}/C3"][s]["gain_vs_sub002"]
        pred = c1 * cost1[s] + c2c * d2 + cu * d3
        row[s] = {"predicted_delta": round(pred, 4), "observed_delta": round(obs[s], 4), "z": round((obs[s] - pred) / sd[s], 2)}
    out["profiles"][prof] = row
json.dump(out, open(os.path.join(HERE, "posthoc_lb_check.json"), "w"), indent=2)
print(json.dumps(out, indent=1))

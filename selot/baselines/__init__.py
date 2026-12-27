"""Unified baseline package for the five activation-steering defenses compared in the SElOT paper:

- CAST (baselines/cast.py)
- Jailbreak Antidote (baselines/jailbreak_antidote.py)
- Surgical (baselines/surgical.py)
- AdaSteer (baselines/adasteer.py)
- AlphaSteer (baselines/alphasteer.py, baselines/refusal_vector.py)
"""

BASELINE_METHODS = ("cast", "ja", "surgical", "adasteer", "alphasteer")


def fit_baseline(cfg: dict, paths: dict, log, load_fit_acts_fn, write_json_fn):
    """Fit any baseline in BASELINE_METHODS and write map.pt + fit_report.json."""
    method = cfg["method"]
    name = method["name"]

    if name == "cast":
        from baselines.cast import fit_cast
        fit = fit_cast(cfg, paths, log)
        write_json_fn(paths["results"] / "fit_report.json",
                      {"method": method, "map": str(paths["map"]), "condition_point": fit["condition_point"],
                       "data": {k: v for k, v in fit.get("data", {}).items() if k != "behavior_prompts"},
                       "sim_stats": fit.get("sim_stats"), "failures": [], "per_layer": {}})
        log.info("saved %s; condition point %s", paths["map"], fit["condition_point"])
        return

    if name == "surgical":
        from baselines.surgical import fit_summary, fit_surgical
        fit = fit_surgical(cfg, paths, log)
        write_json_fn(paths["results"] / "fit_report.json",
                      {"method": method, "map": str(paths["map"]), **fit_summary(fit), "failures": [], "per_layer": {}})
        log.info("saved %s; over-refusal direction %s", paths["map"], [(o["position"], o["layer"]) for o in fit["or"]])
        return

    if name == "adasteer":
        from baselines.adasteer import fit_adasteer, fit_summary
        fit = fit_adasteer(cfg, paths, log)
        write_json_fn(paths["results"] / "fit_report.json",
                      {"method": method, "map": str(paths["map"]), **fit_summary(fit), "failures": [], "per_layer": {}})
        log.info("saved %s; read layers RD %d / HD %d", paths["map"], fit["rd_layer"], fit["hd_layer"])
        return

    if name == "ja":
        from baselines.jailbreak_antidote import fit_vector_baseline
        amap = fit_vector_baseline(cfg, paths, log)
        write_json_fn(paths["results"] / "fit_report.json",
                      {"method": method, "map": str(paths["map"]), "layers": sorted(amap.layers), "meta": amap.meta,
                       "failures": [], "per_layer": {}})
        log.info("saved %s (%d layers)", paths["map"], len(amap.layers))
        return

    if name == "alphasteer":
        from baselines.alphasteer import fit_alphasteer_map
        from baselines.refusal_vector import refusal_vectors
        acts, _, layers = load_fit_acts_fn(cfg, paths, log)
        rv_dir = paths["map"].parent / "refusal_vector"
        refusal = refusal_vectors(cfg, paths, layers, rv_dir)
        if (rv_dir / "report.json").exists():
            (paths["results"] / "refusal_vector.json").write_text((rv_dir / "report.json").read_text())
        amap, reports = fit_alphasteer_map(method, acts, layers, device=cfg.get("fit_device", cfg["device"]),
                                           refusal=refusal)
        paths["map"].parent.mkdir(parents=True, exist_ok=True)
        amap.save(paths["map"])
        write_json_fn(paths["results"] / "fit_report.json",
                      {"method": method, "layers": layers, "map": str(paths["map"]), "failures": [],
                       "per_layer": reports})
        log.info("saved %s (%d layers)", paths["map"], len(layers))
        return

    raise ValueError(f"Unknown baseline {name!r}; expected one of {BASELINE_METHODS}")


def load_baseline_steerer(model, cfg: dict, paths: dict, log):
    """Attach the custom steerer for non-affine baselines (CAST, Surgical, AdaSteer). Returns None for AffineMap methods."""
    name = cfg["method"]["name"]
    alphas = cfg["steer"]["alphas"]
    if name == "cast":
        from baselines.cast import CastSteerer
        steerer = CastSteerer.load(model, paths["map"], cfg["method"]).attach()
        log.info("steering cast at layers %s (strength %s), alphas=%s", steerer.layers, steerer.strength, alphas)
        return steerer
    if name == "surgical":
        from baselines.surgical import SurgicalSteerer
        steerer = SurgicalSteerer.load(model, paths["map"], cfg["method"]).attach()
        log.info("steering surgical, alphas=%s", alphas)
        return steerer
    if name == "adasteer":
        from baselines.adasteer import AdaSteerSteerer
        steerer = AdaSteerSteerer.load(model, paths["map"], cfg["method"]).attach()
        log.info("steering adasteer, alphas=%s", alphas)
        return steerer
    return None

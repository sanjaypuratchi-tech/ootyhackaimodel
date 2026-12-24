"""Helper script to verify Python version and bootstrap the Ghost Population dataset."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--check-version":
        ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
        return 0 if ok else 1

    from beyond_the_canopy.ghost_population.cleaning import clean_and_validate_ghost_datasets
    from beyond_the_canopy.ghost_population.discovery import analyze_ghost_population_trends
    from beyond_the_canopy.ghost_population.occupancy import run_multi_season_occupancy_pipeline
    from beyond_the_canopy.ghost_population.optimiser import optimize_field_verification_sites

    import os
    import zipfile

    env_zip = os.getenv("BTC_GHOST_ZIP", "").strip()
    archive: Path | None = Path(env_zip) if (env_zip and Path(env_zip).exists()) else None
    if archive is None:
        for d in (Path("data/ghost_population"), Path.cwd(), Path.cwd() / "datasets", Path.home() / "Downloads"):
            if not d.exists():
                continue
            for zp in sorted(d.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    with zipfile.ZipFile(zp, "r") as zf:
                        names = [Path(n).name.lower() for n in zf.namelist()]
                        if "sites.csv" in names and "detector_outputs.csv" in names:
                            archive = zp
                            break
                except Exception:
                    continue
            if archive is not None:
                break
    raw_dir = Path("data/ghost_population/raw")
    if archive is None and not (raw_dir / "sites.csv").exists():
        print("[INFO] Ghost Population raw CSVs not found; skipping bootstrap.")
        return 0

    ds = clean_and_validate_ghost_datasets(archive_path=archive)
    occ = run_multi_season_occupancy_pipeline(ds)
    analyze_ghost_population_trends(occ.predictions)
    plan = optimize_field_verification_sites(occ.predictions, ds.sites)
    print(
        "Ghost Population ready:",
        occ.cal_cv_report["dynamic_occupancy_hmm_metrics"],
        "| MILP:",
        plan["total_sites_selected"],
        "sites,",
        plan["total_resource_allocated"],
        "/30 units",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

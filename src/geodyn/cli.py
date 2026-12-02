"""Command-line tool: load a simulation output file into the database.

Examples:
  geodyn-ingest run01 sample_data/model_01/earthDIM_time.dat
  geodyn-ingest run01 sample_data/model_01/earthDIM_time.dat --derive --window 20
  geodyn-ingest run01 sample_data/model_01/TTGmass.dat --kind crustalmass \\
      --derive --par-file sample_data/model_01/earthDIM_parameters.dat
  geodyn-ingest run01_plates sample_data/model_01/earthDIM_plates_analyse.dat --kind plates
  geodyn-ingest run01_potential sample_data/model_01/potentialT.dat --kind potential_temp

With --derive the analysis functions are applied and the results are stored as extra
quantities: Qtop_TW, Qbot_TW, Tmean_smooth, Vrms_smooth (timeseries), mobility_smooth
(plates), TTG_mass_kg (crustalmass, needs --par-file) and potential_T = t200 + sd200
(potential_temp).
"""

import argparse

from . import db, derive, io
from .analysis import determine_domain_scaling

# kind -> reader, step column (None = use the row number), columns, default quantities
KINDS = {
    "timeseries": (io.read_timeseries, "istep", io.COLUMNS_timeseries,
                   ["Tmean", "Tcmb", "Vrms", "F_top", "F_bot"]),
    "crustalmass": (io.read_crustalmass, "timestep", io.COLUMNS_crustalmass,
                    ["lowP", "medP", "highP"]),
    "plates": (io.read_plates, "istep", io.COLUMNS_plates,
               ["mobility", "f80"]),
    "potential_temp": (io.read_potential_temp, None, io.COLUMNS_potential_temp,
                       ["temp", "t200", "sd200"]),
}


def apply_derive(kind, df, window, par_file, parser):
    """Return (DataFrame with derived columns, names of the new quantities)."""
    if kind == "timeseries":
        return derive.derive_timeseries(df, window), derive.DERIVED_TIMESERIES
    if kind == "plates":
        return derive.derive_plates(df, window), derive.DERIVED_PLATES
    if kind == "potential_temp":
        return derive.derive_potential_temp(df), derive.DERIVED_POTENTIAL_TEMP
    if kind == "crustalmass":
        if not par_file:
            parser.error("--derive with --kind crustalmass needs --par-file")
        scaling = determine_domain_scaling(par_file)
        return derive.derive_crustalmass(df, scaling), derive.DERIVED_CRUSTALMASS
    parser.error(f"--derive is not available for --kind {kind}")  # not reached: all kinds handled


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="geodyn-ingest", description="Load a simulation output file into the database."
    )
    parser.add_argument("run_id", help="Name to store the run under")
    parser.add_argument("dat_file", help="Path to the .dat file")
    parser.add_argument("--kind", choices=sorted(KINDS), default="timeseries",
                        help="Which file format this is (default: timeseries)")
    parser.add_argument("--quantities", nargs="+", default=None,
                        help="Columns to store (default depends on --kind)")
    parser.add_argument("--derive", action="store_true",
                        help="Also compute and store derived quantities")
    parser.add_argument("--window", type=int, default=10,
                        help="Moving-average window for derived quantities (default: 10)")
    parser.add_argument("--par-file", default=None,
                        help="Parameter file (needed to derive crustal mass)")
    parser.add_argument("--database-url", default=None, help="Defaults to $DATABASE_URL")
    args = parser.parse_args(argv)

    reader, step_col, columns, default_quantities = KINDS[args.kind]
    df = reader(args.dat_file)

    extra = []
    if args.derive:
        df, extra = apply_derive(args.kind, df, args.window, args.par_file, parser)

    quantities = args.quantities or (default_quantities + extra)
    unknown = [q for q in quantities if q not in list(columns) + extra]
    if unknown:
        parser.error(
            f"Unknown quantities for '{args.kind}': {unknown}. Choose from {list(columns) + extra}"
        )

    if step_col is None:  # this file has no step column: use the row number
        step_col = "row"
        df[step_col] = range(len(df))

    engine = db.get_engine(args.database_url)
    db.init_db(engine)
    n = db.ingest_timeseries(engine, args.run_id, df, step_col, "time", quantities=quantities)
    print(f"Ingested {n} points for run '{args.run_id}' ({args.kind})")


if __name__ == "__main__":
    main()

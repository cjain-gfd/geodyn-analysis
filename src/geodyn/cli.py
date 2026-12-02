"""Command-line tool: load a simulation output file into the database.

Examples:
  geodyn-ingest run01 sample_data/model_01/earthDIM_time.dat
  geodyn-ingest run01 sample_data/model_01/TTGmass.dat --kind crustalmass
  geodyn-ingest run01_plates sample_data/model_01/earthDIM_plates_analyse.dat --kind plates
  geodyn-ingest run01_potT sample_data/model_01/potentialT.dat --kind potential_temp
  geodyn-ingest run01 sample_data/model_01/earthDIM_time.dat --quantities Tmean Vrms

Several file kinds can be loaded into the same run: each ingest replaces only the
quantities it writes, so quantity names must be unique across kinds.
"""

import argparse

from . import db, io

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
    parser.add_argument("--database-url", default=None, help="Defaults to $DATABASE_URL")
    args = parser.parse_args(argv)

    reader, step_col, columns, default_quantities = KINDS[args.kind]
    quantities = args.quantities or default_quantities
    unknown = [q for q in quantities if q not in columns]
    if unknown:
        parser.error(f"Unknown quantities for '{args.kind}': {unknown}. Choose from {columns}")

    df = reader(args.dat_file)
    if step_col is None:  # this file has no step column: use the row number
        step_col = "row"
        df[step_col] = range(len(df))

    engine = db.get_engine(args.database_url)
    db.init_db(engine)
    n = db.ingest_timeseries(engine, args.run_id, df, step_col, "time", quantities=quantities)
    print(f"Ingested {n} points for run '{args.run_id}' ({args.kind})")


if __name__ == "__main__":
    main()

"""Command line entry point: ``bikecast update | train | forecast | export | serve``."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from . import config


def cmd_update(_: argparse.Namespace) -> None:
    from . import ingest, school, weather

    ingest.update()
    weather.update()
    school.update()


def cmd_train(_: argparse.Namespace) -> None:
    from . import train

    metrics = train.run()
    keys = ("test_period", "hourly", "daily_wape", "model_wape_by_school", "ablation",
            "interval", "forecast_weather")
    print(json.dumps({k: metrics[k] for k in keys}, indent=2))


def cmd_forecast(_: argparse.Namespace) -> None:
    from . import predict, school

    counts = pd.read_parquet(config.COUNTS_FILE)
    fc = predict.forecast(
        predict.load_models(),
        counts,
        pd.read_parquet(config.WEATHER_FILE),
        pd.read_parquet(config.SITES_FILE),
        school.load(),
    )
    predict.save(fc)
    print(f"{fc['site_id'].nunique()} stations, {len(fc)} hourly forecasts")
    accuracy = predict.score(counts)
    if accuracy:
        print("logged forecasts so far:", json.dumps(accuracy))


def cmd_export(_: argparse.Namespace) -> None:
    from . import export

    print("static site written to", export.export())


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("bikecast.api:app", host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="bikecast")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="download counts and weather").set_defaults(func=cmd_update)
    sub.add_parser("train", help="train and evaluate the model").set_defaults(func=cmd_train)
    sub.add_parser("forecast", help="forecast the next 48 hours").set_defaults(func=cmd_forecast)
    sub.add_parser("export", help="write the map as a static site").set_defaults(func=cmd_export)
    serve = sub.add_parser("serve", help="run the API and map")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()

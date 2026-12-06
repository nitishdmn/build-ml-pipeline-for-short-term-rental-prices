#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    if args.min_price > args.max_price:
        raise ValueError("min_price must be less than or equal to max_price")

    with TemporaryDirectory() as directory, wandb.init(job_type="basic_cleaning") as run:
        run.config.update(args)
        logger.info("Loading %s", args.input_artifact)
        data = pd.read_csv(run.use_artifact(args.input_artifact).file())

        logger.info("Filtering prices outside [%s, %s]", args.min_price, args.max_price)
        data = data.loc[data["price"].between(args.min_price, args.max_price)].copy()
        logger.info("Converting last_review to datetime")
        data["last_review"] = pd.to_datetime(data["last_review"])

        inside_nyc = (
            data["longitude"].between(-74.25, -73.50)
            & data["latitude"].between(40.5, 41.2)
        )
        logger.info("Removing %d rows outside the NYC bounds", (~inside_nyc).sum())
        data = data.loc[inside_nyc].copy()
        output_path = Path(directory) / "clean_sample.csv"
        logger.info("Saving %d rows and uploading %s", len(data), args.output_artifact)
        data.to_csv(output_path, index=False)
        artifact = wandb.Artifact(
            args.output_artifact, type=args.output_type, description=args.output_description
        )
        artifact.add_file(str(output_path))
        run.log_artifact(artifact).wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Versioned raw CSV artifact",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned CSV artifact",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="W&B type of the cleaned artifact",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the cleaned artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Inclusive minimum nightly price",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Inclusive maximum nightly price",
        required=True,
    )

    args = parser.parse_args()
    go(args)

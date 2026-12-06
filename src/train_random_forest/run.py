#!/usr/bin/env python
"""
This script trains a Random Forest
"""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib.pyplot as plt

import mlflow
import json

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, FunctionTransformer

import wandb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline


def delta_date_feature(dates):
    """
    Return days since a fixed origin for each review date.
    A fixed origin makes single-row and batch predictions consistent.
    """
    date_sanitized = pd.DataFrame(dates).apply(pd.to_datetime)
    return (date_sanitized - pd.Timestamp("2010-01-01")).apply(
        lambda column: column.dt.days
    ).to_numpy()



logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):

    with TemporaryDirectory() as directory, wandb.init(job_type="train_random_forest") as run:
        run.config.update(args)
        with open(args.rf_config) as fp:
            rf_config = json.load(fp)
        rf_config["random_state"] = args.random_seed
        run.config.update(rf_config)

        # Fetch the training and validation data and record its lineage.
        logger.info("Downloading %s", args.trainval_artifact)
        X = pd.read_csv(run.use_artifact(args.trainval_artifact).file())
        y = X.pop("price")
        stratify = X[args.stratify_by] if args.stratify_by != "none" else None
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=args.val_size, stratify=stratify, random_state=args.random_seed
        )

        # Fit feature preprocessing and the forest on the training split.
        sk_pipe, processed_features = get_inference_pipeline(rf_config, args.max_tfidf_features)
        logger.info("Fitting random forest")
        sk_pipe.fit(X_train, y_train)
        y_pred = sk_pipe.predict(X_val)
        r_squared = sk_pipe.score(X_val, y_val)
        mae = mean_absolute_error(y_val, y_pred)
        logger.info("Validation R² %.4f, MAE $%.2f", r_squared, mae)

        # Export the complete inference pipeline in MLflow sklearn format.
        model_directory = Path(directory) / "random_forest_dir"
        mlflow.sklearn.save_model(sk_pipe, str(model_directory))

        # Publish the candidate and its validation metrics in W&B.
        artifact = wandb.Artifact(
            args.output_artifact,
            type="model_export",
            description="Fitted preprocessing and random forest for nightly price inference",
            metadata={
                **rf_config,
                "max_tfidf_features": args.max_tfidf_features,
                "mae": mae,
                "r2": r_squared,
            },
        )
        artifact.add_dir(str(model_directory))
        run.summary["r2"] = r_squared
        run.summary["mae"] = mae
        fig = plot_feature_importance(sk_pipe, processed_features)
        run.log({"feature_importance": wandb.Image(fig)})
        plt.close(fig)
        run.log_artifact(artifact).wait()


def plot_feature_importance(pipe, feat_names):
    preprocessor = pipe["preprocessor"]
    importances = pipe["random_forest"].feature_importances_
    # Sum encoded borough categories and title tokens back into their source features.
    feat_imp = np.concatenate([
        np.atleast_1d(importances[preprocessor.output_indices_["ordinal_cat"]].sum()),
        np.atleast_1d(importances[preprocessor.output_indices_["non_ordinal_cat"]].sum()),
        importances[preprocessor.output_indices_["impute_zero"]],
        np.atleast_1d(importances[preprocessor.output_indices_["transform_date"]].sum()),
        np.atleast_1d(importances[preprocessor.output_indices_["transform_name"]].sum()),
    ])
    fig_feat_imp, sub_feat_imp = plt.subplots(figsize=(10, 10), layout='constrained')  # Using constrained layout
    sub_feat_imp.bar(np.arange(feat_imp.shape[0]), feat_imp, color="r", align="center")
    sub_feat_imp.set_xticks(np.arange(feat_imp.shape[0]))
    sub_feat_imp.set_xticklabels(feat_names, rotation=90)
    return fig_feat_imp


def get_inference_pipeline(rf_config, max_tfidf_features):
    # Let's handle the categorical features first
    # Ordinal categorical are categorical values for which the order is meaningful, for example
    # for room type: 'Entire home/apt' > 'Private room' > 'Shared room'
    ordinal_categorical = ["room_type"]
    non_ordinal_categorical = ["neighbourhood_group"]
    ordinal_categorical_preproc = OrdinalEncoder(
        categories=[["Shared room", "Private room", "Entire home/apt"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
    )
    non_ordinal_categorical_preproc = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )

    # Let's impute the numerical columns to make sure we can handle missing values
    # (note that we do not scale because the RF algorithm does not need that)
    zero_imputed = [
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
        "longitude",
        "latitude"
    ]
    zero_imputer = SimpleImputer(strategy="constant", fill_value=0)

    # A MINIMAL FEATURE ENGINEERING step:
    # we create a feature that represents the number of days passed since the last review
    # First we impute the missing review date with an old date (because there hasn't been
    # a review for a long time), and then we create a new feature from it,
    date_imputer = make_pipeline(
        SimpleImputer(strategy='constant', fill_value='2010-01-01'),
        FunctionTransformer(delta_date_feature, check_inverse=False, validate=False)
    )

    # Some minimal NLP for the "name" column
    name_tfidf = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=""),
        FunctionTransformer(
            lambda x: x.ravel(),
            validate=False,
            feature_names_out="one-to-one",
        ),
        TfidfVectorizer(
            binary=False,
            max_features=max_tfidf_features,
            stop_words="english",
        ),
    )
    
    # Let's put everything together
    preprocessor = ColumnTransformer(
        transformers=[
            ("ordinal_cat", ordinal_categorical_preproc, ordinal_categorical),
            ("non_ordinal_cat", non_ordinal_categorical_preproc, non_ordinal_categorical),
            ("impute_zero", zero_imputer, zero_imputed),
            ("transform_date", date_imputer, ["last_review"]),
            ("transform_name", name_tfidf, ["name"])
        ],
        remainder="drop",  # This drops the columns that we do not transform
    )

    processed_features = ordinal_categorical + non_ordinal_categorical + zero_imputed + ["last_review", "name"]

    # Create random forest
    random_forest = RandomForestRegressor(**rf_config)

    sk_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("random_forest", random_forest),
    ])

    return sk_pipe, processed_features


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train and export a random forest price model")

    parser.add_argument(
        "--trainval_artifact",
        type=str,
        help="Artifact containing the training dataset. It will be split into train and validation"
    )

    parser.add_argument(
        "--val_size",
        type=float,
        help="Size of the validation split. Fraction of the dataset, or number of items",
    )

    parser.add_argument(
        "--random_seed",
        type=int,
        help="Seed for random number generator",
        default=42,
        required=False,
    )

    parser.add_argument(
        "--stratify_by",
        type=str,
        help="Column to use for stratification",
        default="none",
        required=False,
    )

    parser.add_argument(
        "--rf_config",
        help="Path to a JSON configuration passed to the "
        "scikit-learn constructor for RandomForestRegressor.",
        required=True,
    )

    parser.add_argument(
        "--max_tfidf_features",
        help="Maximum number of words to consider for the TFIDF",
        default=10,
        type=int
    )

    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name for the output serialized model",
        required=True,
    )

    args = parser.parse_args()

    go(args)

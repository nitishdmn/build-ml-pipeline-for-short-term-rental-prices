import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_name="config", config_path=".")
def go(config: DictConfig):
    main, etl, modeling = config.main, config.etl, config.modeling
    artifacts = config.artifacts
    os.environ["WANDB_PROJECT"] = main.project_name
    os.environ["WANDB_RUN_GROUP"] = main.experiment_name

    root = Path(hydra.utils.get_original_cwd())
    components = root / main.components_repository

    def execute(directory, **parameters):
        mlflow.run(str(directory), "main", env_manager=main.env_manager,
                   parameters=parameters)

    with TemporaryDirectory() as tmp_dir:
        # Keep the serialized configuration unique to this invocation.
        rf_config = os.path.join(tmp_dir, "rf_config.json")
        prices = {"min_price": etl.min_price, "max_price": etl.max_price}
        split = {"random_seed": modeling.random_seed, "stratify_by": modeling.stratify_by}
        steps = {
            "download": (components / "get_data", {
                "sample": etl.sample,
                **OmegaConf.to_container(artifacts.raw),
            }),
            "basic_cleaning": (root / "src/basic_cleaning", {
                "input_artifact": artifacts.raw_current,
                **OmegaConf.to_container(artifacts.cleaned),
                **prices,
            }),
            "data_check": (root / "src/data_check", {
                "csv": artifacts.clean_current,
                "ref": artifacts.clean_reference,
                "kl_threshold": config.data_check.kl_threshold,
                **prices,
            }),
            "data_split": (components / "train_val_test_split", {
                "input": artifacts.clean_current,
                "test_size": modeling.test_size,
                **split,
            }),
            "train_random_forest": (root / "src/train_random_forest", {
                "trainval_artifact": artifacts.trainval,
                "output_artifact": artifacts.model,
                "rf_config": rf_config,
                "val_size": modeling.val_size,
                "max_tfidf_features": modeling.max_tfidf_features,
                **split,
            }),
            "test_regression_model": (components / "test_regression_model", {
                "mlflow_model": artifacts.production_model,
                "test_dataset": artifacts.test,
            }),
        }
        active = ([step for step in steps if step != "test_regression_model"]
                  if main.steps == "all" else [step.strip() for step in main.steps.split(",")])
        unknown = set(active) - steps.keys()
        if unknown:
            raise ValueError(f"Unknown pipeline steps: {', '.join(sorted(unknown))}")

        if "train_random_forest" in active:
            with open(rf_config, "w+") as fp:
                json.dump(dict(config["modeling"]["random_forest"].items()), fp)

        for step, (directory, parameters) in steps.items():
            if step in active:
                execute(directory, **parameters)


if __name__ == "__main__":
    go()

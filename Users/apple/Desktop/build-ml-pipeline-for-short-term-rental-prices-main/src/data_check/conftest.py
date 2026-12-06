import pytest
import pandas as pd
import wandb


def pytest_addoption(parser):
    parser.addoption("--csv", action="store")
    parser.addoption("--ref", action="store")
    parser.addoption("--kl_threshold", action="store")
    parser.addoption("--min_price", action="store")
    parser.addoption("--max_price", action="store")


@pytest.fixture(scope="session")
def tracking_run():
    with wandb.init(job_type="data_tests") as run:
        yield run


@pytest.fixture(scope="session")
def data(request, tracking_run):
    artifact = request.config.option.csv
    if not artifact:
        pytest.fail("You must provide the --csv option on the command line")
    return pd.read_csv(tracking_run.use_artifact(artifact).file())


@pytest.fixture(scope="session")
def ref_data(request, tracking_run):
    artifact = request.config.option.ref
    if not artifact:
        pytest.fail("You must provide the --ref option on the command line")
    return pd.read_csv(tracking_run.use_artifact(artifact).file())


@pytest.fixture(scope='session')
def kl_threshold(request):
    kl_threshold = request.config.option.kl_threshold

    if kl_threshold is None:
        pytest.fail("You must provide a threshold for the KL test")

    return float(kl_threshold)

@pytest.fixture(scope='session')
def min_price(request):
    min_price = request.config.option.min_price

    if min_price is None:
        pytest.fail("You must provide min_price")

    return float(min_price)

@pytest.fixture(scope='session')
def max_price(request):
    max_price = request.config.option.max_price

    if max_price is None:
        pytest.fail("You must provide max_price")

    return float(max_price)

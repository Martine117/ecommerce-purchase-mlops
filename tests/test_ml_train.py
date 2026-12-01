import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from ml.train import build_models, choose_threshold, evaluate, save_model


@pytest.fixture
def inputs():
    n = 80
    return pd.DataFrame({
        "Month": ["Mar", "Nov"] * (n // 2),
        "OperatingSystems": [1] * n,
        "Browser": [1, 2] * (n // 2),
        "Region": [1] * n,
        "TrafficType": [1] * n,
        "VisitorType": ["New_Visitor", "Returning_Visitor"] * (n // 2),
        "Weekend": [False, True] * (n // 2),
    })


def test_threshold_maximizes_validation_f1():
    assert choose_threshold([False, True, True, False], [0.1, 0.4, 0.6, 0.3]) == 0.4
    assert choose_threshold([True, False, False, True], [0.9, 0.8, 0.7, 0.6]) == 0.9


@pytest.mark.parametrize("name", ["logistic", "random_forest"])
def test_mlflow_round_trip_and_unseen_categories(tmp_path, inputs, name):
    labels = inputs["Weekend"]
    model = build_models()[name].fit(inputs, labels)
    model.set_params(classifier__threshold=0.8)
    path = tmp_path / name
    save_model(model, path, inputs.head(3), {"threshold": 0.8})
    native = mlflow.sklearn.load_model(str(path))
    portable = mlflow.pyfunc.load_model(str(path))
    request = inputs.iloc[:3].copy()
    request.loc[0, "Browser"] = 999
    request.loc[0, "Month"] = "Jan"
    scores = native.predict_proba(request)[:, 1]
    assert scores.shape == (3,)
    assert np.all((0 <= scores) & (scores <= 1))
    predictions = portable.predict(request)
    assert predictions.dtype == bool
    np.testing.assert_array_equal(predictions, scores >= 0.8)
    np.testing.assert_array_equal(predictions, model.predict(request))
    with pytest.raises(MlflowException):
        portable.predict(request.drop(columns="Month"))
    with pytest.raises(MlflowException):
        portable.predict(request.assign(Browser="invalid"))
    with pytest.raises(MlflowException):
        portable.predict(request.assign(Browser=np.nan))
    assert sum(map(sum, evaluate(native, inputs, labels)["confusion_matrix"])) == len(inputs)

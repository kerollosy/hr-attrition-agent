import pytest

from src.tools.ml_tool import predict_attrition_raw


@pytest.fixture
def sample_input():
    return {
        "OverTime": "Yes",
        "JobRole": "Sales Executive",
        "Department": "Sales",
        "JobSatisfaction": 1,
        "WorkLifeBalance": 1,
        "MonthlyIncome": 2500,
        "YearsAtCompany": 2,
        "YearsSinceLastPromotion": 2,
    }


def test_valid_prediction(sample_input):
    result = predict_attrition_raw(sample_input)
    assert result["status"] == "ok"
    assert result["tool"] == "predict_attrition_tool"
    assert 0.0 <= result["attrition_probability"] <= 1.0
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert "disclaimer" in result


def test_predict_attrition_what_if_improvement(sample_input):
    """Removing overtime and improving satisfaction should lower predicted attrition risk."""
    baseline = predict_attrition_raw(sample_input)
    improved = predict_attrition_raw(
        {
            **sample_input,
            "OverTime": "No",
            "JobSatisfaction": 4,
        }
    )

    assert baseline["status"] == "ok"
    assert improved["status"] == "ok"
    assert improved["attrition_probability"] < baseline["attrition_probability"]


def test_invalid_input_returns_error(sample_input):
    sample_input["JobSatisfaction"] = 9  # invalid value
    out = predict_attrition_raw(sample_input)
    assert out["status"] == "error"
    assert out["error_type"] == "validation_error"


def test_missing_field_returns_error(sample_input):
    sample_input.pop("OverTime")
    out = predict_attrition_raw(sample_input)
    assert out["status"] == "error"
    assert out["error_type"] == "validation_error"


@pytest.mark.parametrize(
    "override",
    [
        {"OverTime": "Maybe"},  # invalid Literal
        {"Department": "Marketing"},  # invalid Department
        {"JobSatisfaction": 9},  # > 4
        {"WorkLifeBalance": 0},  # < 1
        {"MonthlyIncome": 0},  # must be > 0
        {"YearsSinceLastPromotion": 5},  # > YearsAtCompany (2)
    ],
)
def test_invalid_inputs_return_validation_error(sample_input, override):
    out = predict_attrition_raw({**sample_input, **override})
    assert out["status"] == "error"
    assert out["error_type"] == "validation_error"
    assert out["details"]


def test_missing_model_file_returns_clean_error(sample_input, monkeypatch):
    from src.tools import ml_tool

    monkeypatch.setattr(ml_tool, "_LOADED_MODEL", None)
    monkeypatch.setattr(ml_tool, "MODEL_PATH", "artifacts/does_not_exist.joblib")

    out = predict_attrition_raw(sample_input)
    assert out["status"] == "error"
    assert out["error_type"] == "model_unavailable"

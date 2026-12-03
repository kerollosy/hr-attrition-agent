from typing import Literal

import joblib
import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, model_validator

MODEL_PATH = "artifacts/attrition_model.joblib"

# Module-level cache so we only load the joblib file from disk once
_LOADED_MODEL = None

TOOL_NAME = "predict_attrition_tool"


def _get_model():
    global _LOADED_MODEL
    if _LOADED_MODEL is None:
        _LOADED_MODEL = joblib.load(
            MODEL_PATH
        )
    return _LOADED_MODEL


class AttritionInput(BaseModel):
    OverTime: Literal["Yes", "No"] = Field(
        ...,
        description="Whether the employee works overtime",
    )
    JobRole: Literal[
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources",
    ] = Field(
        ...,
        description="Exact company job role title",
    )
    Department: Literal[
        "Sales",
        "Research & Development",
        "Human Resources",
    ] = Field(
        ...,
        description="Employee department",
    )
    JobSatisfaction: int = Field(
        ...,
        ge=1,
        le=4,
        description="Job satisfaction score from 1 (Low) to 4 (Very High).",
    )
    WorkLifeBalance: int = Field(
        ...,
        ge=1,
        le=4,
        description="Work-life balance score from 1 (Bad) to 4 (Best).",
    )
    MonthlyIncome: float = Field(
        ...,
        gt=0,
        description="Monthly income in USD.",
    )
    YearsAtCompany: int = Field(
        ...,
        ge=0,
        le=50,
        description="Total years the employee has worked at the company",
    )
    YearsSinceLastPromotion: int = Field(
        ...,
        ge=0,
        le=50,
        description="Years since the employee's last promotion",
    )

    @model_validator(mode="after")
    def promotion_within_tenure(self):
        if self.YearsSinceLastPromotion > self.YearsAtCompany:
            raise ValueError("YearsSinceLastPromotion cannot exceed YearsAtCompany")
        return self


def _categorize_risk(probability: float) -> str:
    """Convert a continuous probability [0.0, 1.0] into a clear HR risk tier."""
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def predict_attrition_raw(features: dict) -> dict:
    """Plain Python function: easy to test without any LLM."""
    try:
        validated = AttritionInput(**features)
    except ValidationError as e:
        details = [
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in e.errors()
        ]
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "validation_error",
            "message": "Invalid employee input features.",
            "hint": "Ask the user for the missing or corrected values. Do not guess.",
            "details": details,
        }
    try:
        row = pd.DataFrame([validated.model_dump()])
        probability = float(_get_model().predict_proba(row)[0, 1])
    except FileNotFoundError:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "model_unavailable",
            "message": "Trained model file not found.",
            "hint": "Internal problem. Do not ask the user for input; "
            "report that the prediction tool is unavailable.",
        }
    except Exception as e:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "prediction_failed",
            "message": "Unexpected error during prediction.",
            "hint": "Internal problem. Do not ask the user for input.",
            "details": str(e),
        }

    return {
        "status": "ok",
        "tool": TOOL_NAME,
        "attrition_probability": round(probability, 4),
        "attrition_percentage": f"{probability * 100:.1f}%",
        "risk_level": _categorize_risk(probability),
        "inputs_used": validated.model_dump(),
        "disclaimer": "Educational HR decision-support estimate only. Do not use for automated employment decisions.",
    }


@tool(args_schema=AttritionInput.model_json_schema())
def predict_attrition_tool(**features) -> dict:
    """Estimate an employee's attrition probability and risk level (Low, Medium, High)
    from 8 anonymized HR attributes. All 8 fields are required: if any is missing,
    ask the user for it instead of guessing.
    For what-if comparisons (e.g. OverTime 'Yes' -> 'No'), call this tool once per
    scenario and compare the results; each call evaluates one employee profile.
    Returns JSON with status 'ok' (probability, risk level, inputs used) or
    status 'error' (error type, details, hint). Educational estimate only."""
    return predict_attrition_raw(features)

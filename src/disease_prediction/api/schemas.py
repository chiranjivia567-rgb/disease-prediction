"""Pydantic request/response models.

Request bodies are generated per disease from the trained model's feature
metadata, so the OpenAPI docs at ``/docs`` show every field with its unit,
valid range and allowed values — and invalid input is rejected with a precise
422 error before it ever reaches the model.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from disease_prediction.inference import MAX_BATCH, DiseaseModel


class Factor(BaseModel):
    feature: str
    label: str
    value: float | None
    display_value: str
    typical_value: str
    impact: float = Field(
        description="Change in predicted probability caused by this value "
        "compared with a typical patient (+ raises risk)."
    )
    direction: Literal["increases", "decreases"]


class PredictionResponse(BaseModel):
    disease: str
    probability: float = Field(ge=0, le=1, description="Predicted probability of the disease.")
    prediction: Literal[0, 1] = Field(description="1 if probability >= threshold.")
    label: str
    risk_level: Literal["low", "moderate", "high"]
    threshold: float
    factors: list[Factor] | None = None
    disclaimer: str | None = None


class BatchResponse(BaseModel):
    disease: str
    count: int
    predictions: list[PredictionResponse]
    disclaimer: str


class Metrics(BaseModel):
    model_config = ConfigDict(extra="allow")
    roc_auc: float
    recall: float
    specificity: float


class DiseaseSummary(BaseModel):
    id: str
    name: str
    description: str
    positive_label: str
    negative_label: str
    model: str
    threshold: float
    n_features: int
    metrics: Metrics
    trained_at: str
    source: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    models_loaded: list[str]
    models_failed: dict[str, str]


def _camel(disease_id: str) -> str:
    return "".join(part.capitalize() for part in disease_id.split("_"))


def build_input_model(model: DiseaseModel) -> type[BaseModel]:
    """A strict request model for one disease, generated from its feature metadata."""
    fields: dict[str, Any] = {}
    for f in model.features:
        description = f["description"] or f["label"]
        if f["unit"]:
            description += f" Unit: {f['unit']}."
        if f["options"]:
            values = tuple(o["value"] for o in f["options"])
            annotation: Any = Literal[values]  # type: ignore[valid-type]
            legend = ", ".join(f"{o['value']} = {o['label']}" for o in f["options"])
            kwargs: dict[str, Any] = {"description": f"{description} Values: {legend}."}
        else:
            annotation = float
            kwargs = {"description": description, "ge": f["min"], "le": f["max"]}
        kwargs["title"] = f["label"]
        if f["required"]:
            fields[f["name"]] = (annotation, Field(..., **kwargs))
        else:
            fields[f["name"]] = (annotation | None, Field(None, **kwargs))

    example = model.bundle.get("examples", {}).get("positive")
    config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [example]} if example else None,
    )
    return create_model(f"{_camel(model.id)}Input", __config__=config, **fields)


def build_batch_model(model: DiseaseModel, item: type[BaseModel]) -> type[BaseModel]:
    return create_model(
        f"{_camel(model.id)}BatchInput",
        __config__=ConfigDict(extra="forbid"),
        records=(list[item], Field(..., min_length=1, max_length=MAX_BATCH)),  # type: ignore[valid-type]
    )

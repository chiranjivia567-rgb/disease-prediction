"""Supported diseases. Importing this package registers every spec.

To add a disease, create a module here that builds a ``DiseaseSpec`` and calls
``register`` — then import it below. Training, the API and the web app pick it up
automatically. Import order is display order.
"""

# isort: off
from disease_prediction.diseases import heart_disease, diabetes, breast_cancer
# isort: on

__all__ = ["heart_disease", "diabetes", "breast_cancer"]

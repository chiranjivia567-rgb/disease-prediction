"""Disease risk prediction from structured medical data.

The package is organised around a *disease registry*: every supported disease is
described once (its features, their clinical meaning, valid ranges and how to load
its data) and the rest of the system — training, evaluation, the REST API and the
web app — is generated from that description. Adding a new disease means adding one
module to ``disease_prediction.diseases``; nothing else has to change.
"""

__version__ = "1.0.0"

DISCLAIMER = (
    "This tool is for educational and research purposes only. It is not a medical "
    "device and must not be used to diagnose, treat or rule out any disease. "
    "Always consult a qualified healthcare professional."
)

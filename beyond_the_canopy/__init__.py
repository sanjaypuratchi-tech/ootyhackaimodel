"""Beyond the Canopy — Autonomous Multimodal Biodiversity Intelligence Platform."""

import os

# Avoid Windows Smart App Control blocking optional SQLAlchemy Cython .pyd extensions
os.environ.setdefault("DISABLE_SQLALCHEMY_CEXT_RUNTIME", "1")
os.environ.setdefault("SQLALCHEMY_DISABLE_CYEXTENSION", "1")

__version__ = "0.1.0"

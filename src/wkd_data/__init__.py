"""weather-kd-data: frozen data releases + the shared protocol toolkit.

Downstream repositories import from this package for everything that must be
identical across modules: release reading (:mod:`wkd_data.reader`), pinned Hub
access (:mod:`wkd_data.hub`), the release.json contract (:mod:`wkd_data.release`),
common CLI flags (:mod:`wkd_data.config`) and the detection evaluator
(:mod:`wkd_data.metrics`).
"""
__version__ = "4.0.0"

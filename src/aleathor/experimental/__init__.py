# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Experimental spectrum, engineering-analysis, and detector workflows.

These APIs are under development and may change without compatibility
guarantees. Import them explicitly from ``aleathor.experimental`` or its
``spectra``, ``responses``, and ``detectors`` submodules.

Core nuclear data, material resolution, and neutron-to-photon responses remain
available from ``aleathor.nucdata``.
"""

from .spectra import Spectrum, NeutronSpectrum
from .responses import (
    Reaction,
    ReactionContributor,
    SpectralContributions,
    ReactionResponse,
    ResponseResult,
    ReactionRateTable,
    NuclearAnalysis,
    HeatingResult,
    MaterialComparison,
    compare_materials,
)
from .detectors import (
    IncidentSpectrum,
    ResponseMatrix,
    EffectiveAreaResponse,
    DetectorPrediction,
)

__all__ = [
    "Spectrum", "NeutronSpectrum", "Reaction", "ReactionContributor",
    "SpectralContributions", "ReactionResponse", "ResponseResult",
    "ReactionRateTable", "NuclearAnalysis", "HeatingResult",
    "MaterialComparison", "compare_materials", "IncidentSpectrum",
    "ResponseMatrix", "EffectiveAreaResponse", "DetectorPrediction",
]

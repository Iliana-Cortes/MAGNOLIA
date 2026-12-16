"""Small compatibility helpers."""

import numpy as np

# numpy >= 2.0 renamed trapz to trapezoid (trapz is removed in later versions)
trapezoid = getattr(np, "trapezoid", None) or np.trapz

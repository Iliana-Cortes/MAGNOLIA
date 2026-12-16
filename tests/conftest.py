import numpy as np
import pandas as pd
import pytest

import magnolia


@pytest.fixture
def simple_model():
    """Flat power law (gamma = 0) and one Hβ Gaussian, z = 0.02."""
    components = pd.DataFrame({'line': ['Hβ'], 'component': ['broad'], 'center': [4861.0], 'sigma': [20.0],
                               'amplitude': [1.0], 'variable': [True]})
    return magnolia.SpectralModel(redshift=0.02, b=1.0, gamma=0.0, components=components,
                                  wavelength_obs=np.arange(4000.0, 6500.0, 1.0))

import importlib.util
from pathlib import Path

import numpy as np


def load_script():
    path=Path('scripts/generate_fixed81_commonality.py')
    spec=importlib.util.spec_from_file_location('fixed81_commonality',path)
    module=importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_adjusted_r_squared_preserves_negative_values_and_rejects_degenerate_series():
    function=load_script().adjusted_r_squared
    value,status=function(np.array([1.,-1.,1.,-1.]),np.array([1.,1.,-1.,-1.]))
    assert status=='estimated' and value is not None and value < 0
    value,status=function(np.array([1.,2.,3.]),np.array([1.,1.,1.]))
    assert value is None and status=='constant_market'
    value,status=function(np.array([1.,1.,1.]),np.array([1.,2.,3.]))
    assert value is None and status=='constant_stock'

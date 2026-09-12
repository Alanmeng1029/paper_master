import hashlib
import pytest
from intraday_volatility.fixed81_checkpoint import verify_identity, verify_window, WINDOW_FILES


def test_resume_rejects_scope_runtime_and_version_changes():
    identity={'config':'a','code':'b','input':'c','runtime':'d','stocks':['X'],'max_windows':1}
    verify_identity(identity,dict(identity))
    for key in identity:
        altered=dict(identity); altered[key]='changed'
        with pytest.raises(ValueError,match='resume refused'): verify_identity(identity,altered)


def test_checkpoint_requires_every_output_and_exact_contents(tmp_path):
    hashes={}
    for name in WINDOW_FILES:
        (tmp_path/name).write_bytes(name.encode())
        hashes[name]=hashlib.sha256(name.encode()).hexdigest()
    verify_window(tmp_path,hashes)
    missing=dict(hashes); missing.pop('models.json')
    with pytest.raises(ValueError,match='inventory'): verify_window(tmp_path,missing)
    (tmp_path/'models.json').write_bytes(b'changed')
    with pytest.raises(ValueError,match='corrupt'): verify_window(tmp_path,hashes)
    (tmp_path/'models.json').unlink()
    with pytest.raises(ValueError,match='corrupt'): verify_window(tmp_path,hashes)

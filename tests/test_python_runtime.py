"""Python policy: accept newer releases without admitting incompatible builds."""

import pytest

from scripts.python_runtime import runtime_info, validate_runtime


@pytest.mark.parametrize('version', [(3, 12), (3, 13), (3, 14), (3, 15)])
def test_standard_newer_python_is_not_rejected_by_an_exact_minor_pin(version):
    info = runtime_info() | {'major': version[0], 'minor': version[1], 'bits': 64, 'machine': 'AMD64', 'implementation': 'CPython', 'free_threaded': False}
    assert validate_runtime(info) == info


@pytest.mark.parametrize('changes', [
    {'major': 3, 'minor': 11}, {'bits': 32}, {'machine': 'ARM64'},
    {'free_threaded': True}, {'implementation': 'PyPy'},
])
def test_unsupported_interpreters_get_a_clear_error(changes):
    info = runtime_info() | {'major': 3, 'minor': 14, 'bits': 64, 'machine': 'AMD64', 'implementation': 'CPython', 'free_threaded': False} | changes
    with pytest.raises(RuntimeError):
        validate_runtime(info)

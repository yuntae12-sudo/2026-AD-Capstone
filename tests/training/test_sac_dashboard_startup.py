"""Startup errors are checked without starting a background server."""
import errno

import pytest

from scripts.web import serve_sac_dashboard as dashboard


@pytest.mark.parametrize('port', [8765, 8766])
def test_occupied_port_reports_browser_address_without_traceback(monkeypatch, capsys, port):
    def occupied(address, handler):
        assert address == ('127.0.0.1', port)
        raise OSError(errno.EADDRINUSE, 'Address already in use')
    monkeypatch.setattr(dashboard, 'ThreadingHTTPServer', occupied)
    with pytest.raises(SystemExit) as exit_info:
        dashboard.main(['--port', str(port)])
    assert exit_info.value.code == 2
    message = capsys.readouterr().err
    assert f'http://localhost:{port}' in message
    assert f'--port {port+1}' in message
    assert '자동으로 종료하지 않습니다' in message
    assert 'Traceback' not in message


def test_other_startup_errors_are_not_hidden(monkeypatch):
    def denied(*args, **kwargs):
        raise OSError(errno.EACCES, 'Permission denied')
    monkeypatch.setattr(dashboard, 'ThreadingHTTPServer', denied)
    with pytest.raises(OSError) as error:
        dashboard.main([])
    assert error.value.errno == errno.EACCES

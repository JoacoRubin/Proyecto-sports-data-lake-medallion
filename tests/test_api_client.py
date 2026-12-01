# =============================================================================
# tests/test_api_client.py — Reintentos de utils/api.py ante rate limit (429).
#
# Con la key publica "123", TheSportsDB corta rafagas con 429. El backoff
# generico (1s, 2s) cae dentro de la misma ventana de rate limit y la liga se
# pierde; ante 429 hay que esperar lo que pida la API o una ventana completa.
# =============================================================================

import pytest
import requests

from utils import api


class _Respuesta:
    def __init__(self, status, json_data=None, headers=None):
        self.status_code = status
        self._json = json_data or {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)

    def json(self):
        return self._json


@pytest.fixture
def esperas(monkeypatch):
    registro: list[float] = []
    monkeypatch.setattr(api.time, "sleep", registro.append)
    return registro


def _servidor(monkeypatch, respuestas):
    cola = list(respuestas)
    monkeypatch.setattr(api.requests, "get", lambda *a, **k: cola.pop(0))


def test_429_con_retry_after_espera_lo_que_pide_la_api(monkeypatch, esperas):
    _servidor(monkeypatch, [
        _Respuesta(429, headers={"Retry-After": "7"}),
        _Respuesta(200, {"teams": [1]}),
    ])

    assert api.obtener_datos_api("u", "/e", campo_datos="teams") == [1]
    assert esperas == [7]


def test_429_sin_retry_after_espera_una_ventana_completa(monkeypatch, esperas):
    _servidor(monkeypatch, [_Respuesta(429), _Respuesta(200, {"teams": [1]})])

    assert api.obtener_datos_api("u", "/e", campo_datos="teams") == [1]
    assert esperas == [api.ESPERA_RATE_LIMIT_S]


def test_error_comun_mantiene_backoff_exponencial(monkeypatch, esperas):
    _servidor(monkeypatch, [
        _Respuesta(500), _Respuesta(503), _Respuesta(200, {"teams": [1]}),
    ])

    assert api.obtener_datos_api("u", "/e", campo_datos="teams") == [1]
    assert esperas == [1, 2]


def test_agotados_los_reintentos_propaga_el_error(monkeypatch, esperas):
    _servidor(monkeypatch, [_Respuesta(429)] * 3)

    with pytest.raises(requests.HTTPError, match="429"):
        api.obtener_datos_api("u", "/e")
    assert len(esperas) == 2

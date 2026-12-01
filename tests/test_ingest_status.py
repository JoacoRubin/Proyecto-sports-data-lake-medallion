# =============================================================================
# tests/test_ingest_status.py — Alerta de ligas fallidas en la ingesta bronze.
#
# Antes, una liga que fallaba quedaba como WARNING en el log y el run seguia
# verde: el refresh estuvo sin datos de ninguna liga durante semanas y solo se
# noto cuando fallaron TODAS. Ahora bronze registra las ligas que fallaron, el
# workflow commitea lo que si llego, y un paso final falla el run si hubo alguna.
# =============================================================================

import json

import pandas as pd
import pytest

from pipelines import bronze_pipeline
from pipelines.ingest_status import guardar_ligas_fallidas, verificar_ligas_fallidas


# --- registro y verificacion --------------------------------------------------

def test_guardar_crea_la_carpeta_y_escribe_las_ligas(tmp_path):
    ruta = tmp_path / "_status" / "ligas_fallidas.json"

    guardar_ligas_fallidas([{"liga": "Italian Serie A", "error": "403"}], ruta)

    assert json.loads(ruta.read_text(encoding="utf-8")) == [
        {"liga": "Italian Serie A", "error": "403"}
    ]


def test_verificar_sin_ligas_fallidas_devuelve_0(tmp_path, capsys):
    ruta = tmp_path / "ligas_fallidas.json"
    guardar_ligas_fallidas([], ruta)

    assert verificar_ligas_fallidas(ruta) == 0
    assert "::error" not in capsys.readouterr().out


def test_verificar_con_ligas_fallidas_devuelve_1_y_emite_anotacion(tmp_path, capsys):
    ruta = tmp_path / "ligas_fallidas.json"
    guardar_ligas_fallidas(
        [
            {"liga": "Italian Serie A", "error": "403 Forbidden"},
            {"liga": "Brazilian Serie A", "error": "timeout"},
        ],
        ruta,
    )

    assert verificar_ligas_fallidas(ruta) == 1

    salida = capsys.readouterr().out
    assert salida.startswith("::error")
    assert "Italian Serie A (403 Forbidden)" in salida
    assert "Brazilian Serie A (timeout)" in salida


def test_verificar_sin_archivo_falla(tmp_path, capsys):
    # Si bronze no dejo registro, no hay forma de saber si las ligas llegaron:
    # se trata como falla, no como "todo bien".
    assert verificar_ligas_fallidas(tmp_path / "no_existe.json") == 1
    assert "::error" in capsys.readouterr().out


# --- bronze registra las ligas que fallaron ---------------------------------

_LIGAS = [
    {"nombre": "Liga OK", "id": "1", "temporada": "2024"},
    {"nombre": "Liga Rota", "id": "2", "temporada": "2024"},
]


def _equipos(liga_nombre):
    if liga_nombre == "Liga Rota":
        raise RuntimeError("403 Client Error: Forbidden")
    return pd.DataFrame({"id_equipo": ["10"]})


def _partidos(liga_id, temporada):
    return pd.DataFrame({"id_evento": ["100"], "fecha_extraccion": ["2026-12-01"]})


def test_extraer_devuelve_las_ligas_que_fallaron(monkeypatch):
    monkeypatch.setattr(bronze_pipeline, "LIGAS", _LIGAS)
    monkeypatch.setattr(bronze_pipeline, "extraer_equipos", _equipos)
    monkeypatch.setattr(bronze_pipeline, "extraer_partidos", _partidos)

    equipos, partidos, fallidas = bronze_pipeline._extraer_todas_las_ligas()

    assert len(equipos) == 1
    assert len(partidos) == 1
    assert fallidas == [{"liga": "Liga Rota", "error": "403 Client Error: Forbidden"}]


def test_extraer_sin_ninguna_liga_sigue_abortando(monkeypatch):
    monkeypatch.setattr(bronze_pipeline, "LIGAS", [_LIGAS[1]])
    monkeypatch.setattr(bronze_pipeline, "extraer_equipos", _equipos)
    monkeypatch.setattr(bronze_pipeline, "extraer_partidos", _partidos)

    with pytest.raises(RuntimeError, match="Ninguna liga"):
        bronze_pipeline._extraer_todas_las_ligas()

# =============================================================================
# pipelines/ingest_status.py — Registro de ligas que fallaron en la ingesta.
#
# POR QUE EXISTE
# ---------------
# bronze saltea las ligas que fallan para no perder las demas, pero eso
# dejaba el problema en un WARNING del log con el run en verde: nadie se
# enteraba hasta que fallaban TODAS. Ahora bronze deja la lista en un archivo
# y el workflow, DESPUES de commitear lo que si llego, corre este modulo para
# fallar el run. Resultado: datos frescos de las ligas sanas + mail de alerta.
#
# Ejecutar:  python -m pipelines.ingest_status
# =============================================================================

import json
import sys
from pathlib import Path

from config import RUTA_LIGAS_FALLIDAS


def guardar_ligas_fallidas(fallidas: list[dict], ruta: str | Path = RUTA_LIGAS_FALLIDAS) -> None:
    """Escribe la lista de ligas fallidas ({"liga", "error"}). Vacia = todo OK."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(fallidas, ensure_ascii=False, indent=2), encoding="utf-8")


def verificar_ligas_fallidas(ruta: str | Path = RUTA_LIGAS_FALLIDAS) -> int:
    """Devuelve el exit code: 0 si todas las ligas llegaron, 1 si alguna fallo.

    Emite una anotacion ``::error::`` de GitHub Actions para que el motivo se
    vea en el resumen del run y en el mail, sin tener que abrir el log.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"::error::No se encontro {ruta}: no hay registro de que ligas llegaron.")
        return 1

    fallidas = json.loads(ruta.read_text(encoding="utf-8"))
    if not fallidas:
        print("Todas las ligas devolvieron datos.")
        return 0

    detalle = ", ".join(f"{f['liga']} ({f['error']})" for f in fallidas)
    print(f"::error::{len(fallidas)} liga(s) sin datos: {detalle}")
    return 1


if __name__ == "__main__":
    sys.exit(verificar_ligas_fallidas())

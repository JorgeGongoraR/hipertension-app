"""
Medición de latencia de extremo a extremo del endpoint de predicción.

Envía N solicitudes al endpoint REST desplegado en Azure Machine Learning
y registra el tiempo transcurrido desde el envío del JSON hasta la
recepción de la respuesta (latencia de extremo a extremo).

Reutiliza la lógica de llamada definida en api.py y los valores de
config.py, de modo que la medición use exactamente la misma ruta de
código que la aplicación.

Uso:
    python medir_latencia.py --n 30
    python medir_latencia.py --n 50 --api-key "<TU_API_KEY>"
"""

import argparse
import statistics
import time

from api import call_endpoint
from config import DEFAULT_URL, DEFAULTS


def medir(url: str, api_key: str, n: int, timeout: int) -> list:
    """Envía n solicitudes y devuelve la lista de latencias en segundos."""
    latencias = []
    for i in range(1, n + 1):
        inicio = time.perf_counter()          # reloj monotónico de alta resolución
        try:
            call_endpoint(url, api_key, DEFAULTS, timeout)
            fin = time.perf_counter()
            elapsed = fin - inicio
            latencias.append(elapsed)
            print(f"  Solicitud {i:>3}/{n}: {elapsed:.3f} s")
        except Exception as e:
            print(f"  Solicitud {i:>3}/{n}: ERROR -> {e}")
    return latencias


def resumen(latencias: list) -> None:
    """Imprime estadísticos descriptivos de las latencias medidas."""
    if not latencias:
        print("\nNo se registraron mediciones válidas.")
        return

    print("\n" + "=" * 45)
    print("RESUMEN DE LATENCIA (extremo a extremo)")
    print("=" * 45)
    print(f"  Solicitudes exitosas : {len(latencias)}")
    print(f"  Promedio (media)     : {statistics.mean(latencias):.3f} s")
    print(f"  Mediana              : {statistics.median(latencias):.3f} s")
    print(f"  Mínimo               : {min(latencias):.3f} s")
    print(f"  Máximo               : {max(latencias):.3f} s")
    if len(latencias) > 1:
        print(f"  Desviación estándar  : {statistics.stdev(latencias):.3f} s")
    # Percentil 95: el 95% de las peticiones respondió por debajo de este valor
    p95 = sorted(latencias)[max(0, int(len(latencias) * 0.95) - 1)]
    print(f"  Percentil 95 (p95)   : {p95:.3f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Medir latencia del endpoint de predicción.")
    parser.add_argument("--n", type=int, default=30, help="Número de solicitudes (default: 30)")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL del endpoint")
    parser.add_argument("--api-key", default="", help="API key (Bearer token) si el endpoint la requiere")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout por solicitud en segundos")
    args = parser.parse_args()

    print(f"Enviando {args.n} solicitudes a:\n  {args.url}\n")
    latencias = medir(args.url, args.api_key, args.n, args.timeout)
    resumen(latencias)


if __name__ == "__main__":
    main()

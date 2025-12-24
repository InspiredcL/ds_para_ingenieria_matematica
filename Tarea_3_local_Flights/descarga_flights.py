#!/usr/bin/env python3

"""
Modulo para automatizar la descarga de vuelos
"""


import shutil
import logging
import os
import os.path
import zipfile
import tempfile
import ssl
from urllib.request import urlopen as impl
from urllib.error import URLError
from dateutil.relativedelta import relativedelta
from datetime import datetime

SOURCE = "https://transtats.bts.gov/PREZIP"


def urlopen(url):
    ctx_no_secure = ssl.create_default_context()
    ctx_no_secure.set_ciphers("HIGH:!DH:!aNULL")
    ctx_no_secure.check_hostname = False
    ctx_no_secure.verify_mode = ssl.CERT_NONE
    try:
        return impl(url, context=ctx_no_secure)
    except URLError as e:
        raise URLError(f"Error al abrir la URL '{url}': {e}") from e


def download(year: str, month: str, destdir: str) -> str:
    try:
        logging.info("Solicitando datos para %s-%s-*", year, month)

        url = os.path.join(
            SOURCE,
            f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{int(month)}.zip",
        )
        logging.debug("Intentando descargar %s", url)

        nombre_archivo = os.path.join(destdir, f"{year}{month}.zip")
        with open(nombre_archivo, "wb") as fp:
            response = urlopen(url)
            fp.write(response.read())
        logging.debug("%s guardado", nombre_archivo)
        return nombre_archivo
    except URLError as e:
        raise URLError(f"Error al descargar la URL '{url}': {e}") from e


def zip_to_csv(archivo_zip, directorio_destino, nombre_final):
    try:
        with zipfile.ZipFile(archivo_zip, "r") as zip_ref:
            csv_name = zip_ref.namelist()[0]
            zip_ref.extract(csv_name, path=directorio_destino)

        csv_origen = os.path.join(directorio_destino, csv_name)
        csv_destino = os.path.join(directorio_destino, nombre_final)
        os.rename(csv_origen, csv_destino)

        logging.info("Archivo %s descomprimido", csv_destino)
        return csv_destino

    except zipfile.BadZipFile as e:
        raise zipfile.BadZipFile(
            f"Error al abrir o extraer el archivo ZIP {archivo_zip}: {e}"
        ) from e
    except OSError as e:
        raise OSError(f"Error al manipular archivos o directorios: {e}") from e


def descarga_rango_fechas(
    start_year, start_month, end_year, end_month, destdir
):
    os.makedirs(destdir, exist_ok=True)
    fecha = datetime(year=int(start_year), month=int(start_month), day=1)
    fecha_fin = datetime(year=int(end_year), month=int(end_month), day=1)

    while fecha <= fecha_fin:
        year = str(fecha.year)
        month = f"{fecha.month:02d}"
        try:
            tempdir = tempfile.mkdtemp(prefix="ingest_flights")
            zip_file = download(year, month, tempdir)
            csv_file = zip_to_csv(zip_file, tempdir, f"{year}{month}.csv")
            shutil.move(csv_file, os.path.join(destdir, f"{year}{month}.csv"))
        except Exception as e:
            logging.error("Fallo en %s-%s: %s", year, month, e)
        finally:
            shutil.rmtree(tempdir)
        fecha += relativedelta(months=1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Descarga datos de vuelos desde BTS"
    )
    parser.add_argument("--start_year", required=True)
    parser.add_argument("--start_month", required=True)
    parser.add_argument("--end_year", required=True)
    parser.add_argument("--end_month", required=True)
    parser.add_argument("--destdir", required=True)
    parser.add_argument("--debug", dest="debug", action="store_true")

    args = parser.parse_args()
    if args.debug:
        logging.basicConfig(
            format="%(levelname)s: %(message)s", level=logging.DEBUG
        )
    else:
        logging.basicConfig(
            format="%(levelname)s: %(message)s", level=logging.INFO
        )

    descarga_rango_fechas(
        args.start_year,
        args.start_month,
        args.end_year,
        args.end_month,
        args.destdir,
    )

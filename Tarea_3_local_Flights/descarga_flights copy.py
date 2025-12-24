#!/usr/bin/env python3

"""
Modulo para automatizar la descarga de vuelos
"""


# import shutil
# import logging
# import os
# import os.path
# import zipfile
# import tempfile
# import ssl
# from urllib.request import urlopen as impl
# from urllib.error import URLError

# # SOURCE = "https://storage.googleapis.com/data-science-on-gcp/edition2/raw"
# SOURCE = "https://transtats.bts.gov/PREZIP"


# def urlopen(url):
#     """
#     Abre una URL con un contexto SSL personalizado que deshabilita la
#     verificación de certificados.
#     Esta función es similar a `urllib.request.urlopen()`, pero permite
#     ignorar los errores de verificación de certificados. Úselo con
#     precaución, ya que puede exponer la comunicación a ataques de intermediario.
#     Args:
#         url (str): La URL que se abrirá.
#     Returns:
#         _UrlOpenRet: Un objeto similar a un archivo que se puede usar para
#         leer la respuesta.
#     Raises:
#         URLError: Si hay un error al abrir la URL.
#     """

#     ctx_no_secure = ssl.create_default_context()
#     ctx_no_secure.set_ciphers("HIGH:!DH:!aNULL")
#     ctx_no_secure.check_hostname = False
#     ctx_no_secure.verify_mode = ssl.CERT_NONE
#     try:
#         return impl(url, context=ctx_no_secure)
#     except URLError as e:
#         raise URLError(f"Error al abrir la URL '{url}': {e}") from e


# def download(year: str, month: str, destdir: str) -> str:
#     """
#     Descarga datos de la tabla `on-time performance` de la BTS

#     Args:
#         year (str): Año a procesar, en formato YYYY. Ejemplo: '2023'
#         month (str): Mes a procesar, en formato MM. Ejemplo: '05' para Mayo
#         destdir (str): Directorio donde se guardará el archivo descargado.
#     Returns:
#         str: Nombre del archivo descargado.
#     Raises:
#         URLError: Si ocurre un error al descargar el archivo desde la URL.
#     Notas:
#         - El archivo descargado tendrá el formato YYYYMM.zip.
#         - La función utiliza el módulo `logging` para registrar mensajes de
#         información y depuración.
#     """
#     try:
#         logging.info("Solicitando datos para %s-%s-*", year, month)

#         url = os.path.join(
#             SOURCE,
#             f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{int(month)}.zip",
#         )
#         logging.debug("Intentando descargar %s", url)

#         # Corrección: formatear correctamente el nombre del archivo
#         nombre_archivo = os.path.join(destdir, f"{year}{month}.zip")
#         with open(nombre_archivo, "wb") as fp:
#             response = urlopen(url)
#             fp.write(response.read())
#         logging.debug("%s guardado", nombre_archivo)
#         return nombre_archivo
#     except URLError as e:
#         raise URLError(f"Error al descargar la URL '{url}': {e}") from e


# def zip_to_csv(archivo_zip, directorio_destino):
#     """
#     Extrae un archivo CSV desde un archivo ZIP.

#     Extrae el archivo CSV del archivo ZIP especificado y lo guarda en el
#     directorio de destino.

#     Args:
#         archivo_zip (str): Ruta al archivo ZIP que contiene el archivo CSV.
#         directorio_destino (str): Directorio donde se extraerá y guardará
#         el archivo CSV.

#     Returns:
#         str: Ruta del archivo CSV extraído.

#     Raises:
#         BadZipFile: Si ocurre un error al abrir o extraer el archivo ZIP.
#         OSError: Si hay problemas al manipular los archivos o directorios.
#     """

#     try:
#         zip_ref = zipfile.ZipFile(archivo_zip, "r")
#         cwd = os.getcwd()
#         os.chdir(directorio_destino)
#         zip_ref.extractall()
#         os.chdir(cwd)
#         csvfile = os.path.join(directorio_destino, zip_ref.namelist()[0])
#         zip_ref.close()
#         logging.info("Archivo %s descomprimido", csvfile)
#         return csvfile

#     except zipfile.BadZipFile as e:
#         raise zipfile.BadZipFile(
#             f"Error al abrir o extraer el archivo ZIP {archivo_zip}: {e}"
#         ) from e
#     except OSError as e:
#         raise OSError(f"Error al manipular archivos o directorios: {e}") from e


# def ingest(year, month, file_path):
#     """
#     Descarga y extrae datos de vuelos del sitio web de BTS.

#     Args:
#         year (str): Año a procesar.
#         month (str): Mes a procesar.
#         file_path (str): Directorio destino para guardar los archivos.

#     Returns:
#         str: Ruta del archivo CSV extraído.

#     Raises:
#         URLError, OSError, ValueError, Exception: Propaga errores ocurridos.
#     """
#     tempdir = tempfile.mkdtemp(prefix="ingest_flights")
#     try:
#         zip_file = download(year, month, tempdir)
#         csv_file = zip_to_csv(zip_file, tempdir)
#         # Asegurar que el directorio destino exista
#         os.makedirs(file_path, exist_ok=True)
#         # Mover el archivo CSV al directorio destino
#         destino_final = os.path.join(file_path, os.path.basename(csv_file))
#         shutil.move(csv_file, destino_final)
#         logging.info("Archivo CSV disponible en: %s", destino_final)
#         return destino_final
#     except URLError as e:
#         logging.error("Error downloading data: %s", e)
#         raise URLError(
#             f"Datos para {year}-{month} no disponibles en BTS."
#         ) from e
#     except OSError as e:
#         logging.error("File operation error: %s", e)
#         raise OSError(f"Error processing files for {year}-{month}.") from e
#     except ValueError as e:
#         logging.error("Data parsing error: %s", e)
#         raise ValueError(f"Error parsing data for {year}-{month}.") from e
#     except Exception as e:
#         logging.error("Unexpected error: %s", e)
#         raise ValueError(f"Error loading data for {year}-{month}.") from e
#     finally:
#         logging.debug("Cleaning up by removing %s", tempdir)
#         shutil.rmtree(tempdir)


# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser(
#         description="Descarga datos de vuelos desde el sitio web de BTS"
#     )
#     parser.add_argument(
#         "--path_file", help="Directorio donde guardar los datos", required=True
#     )
#     parser.add_argument(
#         "--year",
#         help="Ejemplo: 2015. Si no se indica, se obtiene por defecto el mes siguiente.",
#         required=True,
#     )
#     parser.add_argument(
#         "--month",
#         help="Especifique 01 para enero. Si no se indica, se obtiene por defecto el mes siguiente.",
#         required=True,
#     )
#     parser.add_argument(
#         "--debug", dest="debug", action="store_true", help="Mensaje de debug"
#     )

#     try:
#         args = parser.parse_args()
#         if args.debug:
#             logging.basicConfig(
#                 format="%(levelname)s: %(message)s", level=logging.DEBUG
#             )
#         else:
#             logging.basicConfig(
#                 format="%(levelname)s: %(message)s", level=logging.INFO
#             )

#         year_ = args.year
#         month_ = args.month
#         logging.debug("Procesando año=%s y mes=%s", year_, month_)
#         csv_path = ingest(year_, month_, args.path_file)
#         logging.info("Archivo CSV disponible en: %s", csv_path)
#     except Exception as er:
#         logging.exception(
#             "Error al procesar datos para el año %s y mes %s. Intente nuevamente más tarde o verifique los parámetros de entrada",
#             year_,
#             month_,
#         )
#         raise ValueError from er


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



# import shutil
# import logging
# import os
# import os.path
# import zipfile
# import tempfile
# import ssl
# import requests
# from urllib.error import URLError
# from tqdm import tqdm
# from dateutil.relativedelta import relativedelta
# from datetime import datetime

# SOURCE = "https://transtats.bts.gov/PREZIP"


# def download(year: str, month: str, destdir: str) -> str:
#     """
#     Descarga archivo ZIP con barra de progreso individual usando tqdm + requests.

#     Args:
#         year (str): Año en formato YYYY.
#         month (str): Mes en formato MM.
#         destdir (str): Directorio destino para guardar el archivo.
#     Returns:
#         str: Ruta completa del archivo descargado.
#     Raises:
#         URLError: Si falla la descarga.
#     """
#     url = os.path.join(
#         SOURCE,
#         f"On_Time_Reporting_Carrier_On_Time_Performance_1987present_{year}_{int(month)}.zip",
#     )
#     nombre_archivo = os.path.join(destdir, f"{year}{month.zfill(2)}.zip")
#     os.makedirs(destdir, exist_ok=True)

#     # Descarga con requests en modo streaming
#     try:
#         response = requests.get(url, stream=True, verify=False)
#         response.raise_for_status()
#     except Exception as e:
#         raise URLError(f"Error HTTP al descargar {url}: {e}")

#     total_size = int(response.headers.get("content-length", 0))
#     block_size = 1024

#     with tqdm(
#         total=total_size,
#         unit="iB",
#         unit_scale=True,
#         desc=f"Descargando {year}{month.zfill(2)}",
#     ) as t:
#         with open(nombre_archivo, "wb") as f:
#             for data in response.iter_content(block_size):
#                 f.write(data)
#                 t.update(len(data))

#     return nombre_archivo


# def zip_to_csv(archivo_zip, directorio_destino):
#     """
#     Extrae archivo CSV desde archivo ZIP en el directorio destino.

#     Args:
#         archivo_zip (str): Ruta del archivo ZIP.
#         directorio_destino (str): Directorio destino para extracción.

#     Returns:
#         str: Ruta del archivo CSV extraído.
#     """
#     try:
#         with zipfile.ZipFile(archivo_zip, "r") as zip_ref:
#             os.makedirs(directorio_destino, exist_ok=True)
#             zip_ref.extractall(directorio_destino)
#             csvfile = os.path.join(directorio_destino, zip_ref.namelist()[0])
#         logging.info("Archivo %s descomprimido", csvfile)
#         return csvfile
#     except zipfile.BadZipFile as e:
#         raise zipfile.BadZipFile(
#             f"Error al abrir o extraer el archivo ZIP {archivo_zip}: {e}"
#         ) from e
#     except OSError as e:
#         raise OSError(f"Error al manipular archivos o directorios: {e}") from e


# def download_range(year_start, month_start, year_end, month_end, destdir):
#     """
#     Descarga archivos mensuales entre fechas con barra de progreso total.

#     Args:
#         year_start (str): Año inicial YYYY.
#         month_start (str): Mes inicial MM.
#         year_end (str): Año final YYYY.
#         month_end (str): Mes final MM.
#         destdir (str): Directorio destino para guardar archivos.
#     """
#     current = datetime(year=int(year_start), month=int(month_start), day=1)
#     end = datetime(year=int(year_end), month=int(month_end), day=1)

#     total_months = (
#         (end.year - current.year) * 12 + (end.month - current.month) + 1
#     )

#     with tqdm(total=total_months, desc="Descargas totales") as pbar:
#         while current <= end:
#             try:
#                 download(
#                     str(current.year), str(current.month).zfill(2), destdir
#                 )
#             except URLError as e:
#                 logging.error(
#                     "Error descargando %s-%s: %s",
#                     current.year,
#                     current.month,
#                     e,
#                 )
#             pbar.update(1)
#             current += relativedelta(months=1)


# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser(
#         description="Descarga datos mensuales de vuelos BTS con progreso"
#     )
#     parser.add_argument(
#         "--destdir",
#         help="Directorio destino para guardar archivos",
#         required=True,
#     )
#     parser.add_argument("--year_start", help="Año inicial YYYY", required=True)
#     parser.add_argument("--month_start", help="Mes inicial MM", required=True)
#     parser.add_argument("--year_end", help="Año final YYYY", required=True)
#     parser.add_argument("--month_end", help="Mes final MM", required=True)
#     parser.add_argument(
#         "--debug",
#         dest="debug",
#         action="store_true",
#         help="Mostrar mensajes de debug",
#     )

#     args = parser.parse_args()
#     if args.debug:
#         logging.basicConfig(
#             format="%(levelname)s: %(message)s", level=logging.DEBUG
#         )
#     else:
#         logging.basicConfig(
#             format="%(levelname)s: %(message)s", level=logging.INFO
#         )

#     logging.debug(
#         "Descargando de %s-%s a %s-%s en %s",
#         args.year_start,
#         args.month_start,
#         args.year_end,
#         args.month_end,
#         args.destdir,
#     )

#     download_range(
#         args.year_start,
#         args.month_start,
#         args.year_end,
#         args.month_end,
#         args.destdir,
#     )

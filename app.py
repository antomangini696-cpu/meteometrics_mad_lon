import pandas as pd
import requests


URL_MAD = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
URL_LON = "https://meteometrics.rlopez.org/clean-historical-data/LON"


def fetch_normalized_data(url: str, city: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    raw_data = response.json()

    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError(f"La API de {city} no devolvió datos.")

    normalized_data = pd.json_normalize(raw_data)
    normalized_data["city"] = city
    return normalized_data


def unify_units(data: pd.DataFrame) -> pd.DataFrame:
    # Las máscaras permiten aplicar cada fórmula solo a las filas que usan esa unidad.
    fahrenheit = data["metrics.temperature.unit"].eq("F")
    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]

    # Conversión vectorizada: °F -> °C.
    data.loc[fahrenheit, temperature_columns] = (
        data.loc[fahrenheit, temperature_columns] - 32
    ) * 5 / 9
    data.loc[fahrenheit, "metrics.temperature.unit"] = "C"

    # Las pulgadas se convierten en milímetros: 1 inch = 25.4 mm.
    inches = data["metrics.precipitation.unit"].eq("inches")
    data.loc[inches, "metrics.precipitation.avg"] = (
        data.loc[inches, "metrics.precipitation.avg"] * 25.4
    )
    data.loc[inches, "metrics.precipitation.unit"] = "mm"

    return data


def enrich_data(data: pd.DataFrame) -> pd.DataFrame:
    # Oscilación térmica mensual: resta entre temperatura máxima y mínima.
    data["thermal_range"] = (
        data["metrics.temperature.max"] - data["metrics.temperature.min"]
    )

    # La lluvia acumulada se calcula en orden mensual dentro de cada ciudad y año.
    data = data.sort_values(["city", "year", "month"])
    data["cumulative_rain_year"] = data.groupby(
        ["city", "year"], sort=False
    )["metrics.precipitation.avg"].cumsum()

    # Dividir por la lluvia evita el uso de bucles fila a fila.
    # Si la lluvia es cero, el índice queda como 0 para no producir infinito.
    rain = data["metrics.precipitation.avg"]
    data["kpi.heat_stress_index"] = (
        data["metrics.temperature.max"].where(rain.ne(0)) / rain.where(rain.ne(0))
    ).fillna(0)

    # Z-score vectorizado: cada mes se compara con la media y desviación de su ciudad.
    city_average = data.groupby("city")["metrics.temperature.avg"].transform("mean")
    city_std = data.groupby("city")["metrics.temperature.avg"].transform("std")
    data["kpi.temp_zscore"] = (
        (data["metrics.temperature.avg"] - city_average).where(city_std.ne(0))
        / city_std.where(city_std.ne(0))
    ).fillna(0)

    return data


try:
    madrid = fetch_normalized_data(URL_MAD, "Madrid")
    londres = fetch_normalized_data(URL_LON, "Londres")
    df_total = pd.concat([madrid, londres], ignore_index=True)
    df_total = unify_units(df_total)
    df_total = enrich_data(df_total)

    print(df_total.head())
    print(f"\nDatos unificados: {len(df_total)} registros")
    print("\nUnidades de temperatura:")
    print(df_total.groupby("city")["metrics.temperature.unit"].unique())
    print("\nUnidades de precipitación:")
    print(df_total.groupby("city")["metrics.precipitation.unit"].unique())
except (requests.exceptions.RequestException, ValueError, KeyError) as error:
    print(f"Error al normalizar y unificar los datos: {error}")
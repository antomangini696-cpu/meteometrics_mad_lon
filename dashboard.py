import calendar

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


URL_MAD = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
URL_LON = "https://meteometrics.rlopez.org/clean-historical-data/LON"
CITY_COLORS = {"Madrid": "#E53935", "Londres": "#1E88E5"}


@st.cache_data(ttl=3600)
def load_data() -> pd.DataFrame:
    """Descarga, normaliza y unifica los datos de ambas ciudades."""
    frames = []

    for city, url in (("Madrid", URL_MAD), ("Londres", URL_LON)):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        raw_data = response.json()
        frame = pd.json_normalize(raw_data)
        frame["city"] = city
        frames.append(frame)

    df_total = pd.concat(frames, ignore_index=True)

    # Las máscaras vectorizadas convierten solo las filas que usan Fahrenheit.
    fahrenheit = df_total["metrics.temperature.unit"].eq("F")
    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]
    df_total.loc[fahrenheit, temperature_columns] = (
        df_total.loc[fahrenheit, temperature_columns] - 32
    ) * 5 / 9
    df_total.loc[fahrenheit, "metrics.temperature.unit"] = "C"

    # Solo las pulgadas se convierten; 1 inch equivale a 25.4 mm.
    inches = df_total["metrics.precipitation.unit"].eq("inches")
    df_total.loc[inches, "metrics.precipitation.avg"] = (
        df_total.loc[inches, "metrics.precipitation.avg"] * 25.4
    )
    df_total.loc[inches, "metrics.precipitation.unit"] = "mm"

    # Métricas derivadas utilizadas por los resúmenes y gráficos.
    df_total["thermal_range"] = (
        df_total["metrics.temperature.max"]
        - df_total["metrics.temperature.min"]
    )

    return df_total.sort_values(["city", "year", "month"])


st.set_page_config(
    page_title="Dashboard climático Madrid y Londres",
    page_icon=":partly_sunny:",
    layout="wide",
)
st.title("Dashboard climático: Madrid y Londres")

try:
    df_total = load_data()

    # Resumen instantáneo: KPIs históricos calculados con Pandas.
    st.subheader("Resumen instantáneo")
    summary_columns = st.columns(2)

    for column, city in zip(summary_columns, ["Madrid", "Londres"]):
        city_data = df_total[df_total["city"] == city]
        latest_year = int(city_data["year"].max())
        latest_data = city_data[city_data["year"] == latest_year]

        with column:
            st.markdown(f"### {city}")
            kpi_columns = st.columns(3)
            kpi_columns[0].metric(
                "Temperatura media",
                f"{latest_data['metrics.temperature.avg'].mean():.1f} °C",
                help=f"Media de {latest_year}",
            )
            kpi_columns[1].metric(
                "Temperatura máxima",
                f"{latest_data['metrics.temperature.max'].max():.1f} °C",
                help=f"Máximo registrado en {latest_year}",
            )
            kpi_columns[2].metric(
                "Precipitación media",
                f"{latest_data['metrics.precipitation.avg'].mean():.1f} mm",
                help=f"Media mensual de {latest_year}",
            )

    # Evolución mensual histórica: promedio de la banda máxima-mínima.
    st.subheader("Evolución temporal y banda de rango térmico")
    evolution_data = (
        df_total.groupby(["city", "month"], as_index=False)
        .agg(
            temp_max=("metrics.temperature.max", "mean"),
            temp_avg=("metrics.temperature.avg", "mean"),
            temp_min=("metrics.temperature.min", "mean"),
        )
        .sort_values("month")
    )
    evolution_data["month_name"] = evolution_data["month"].apply(
        lambda month: calendar.month_name[month]
    )

    evolution_figure = go.Figure()

    for city in ["Madrid", "Londres"]:
        city_data = evolution_data[evolution_data["city"] == city]
        color = CITY_COLORS[city]

        # Líneas de máximos y mínimos delimitan la banda; el promedio queda al centro.
        evolution_figure.add_trace(
            go.Scatter(
                x=city_data["month_name"],
                y=city_data["temp_max"],
                mode="lines",
                line={"width": 1, "color": color},
                name=f"{city}: máx.",
                hovertemplate="%{x}<br>Máxima: %{y:.1f} °C<extra></extra>",
            )
        )
        evolution_figure.add_trace(
            go.Scatter(
                x=city_data["month_name"],
                y=city_data["temp_min"],
                mode="lines",
                line={"width": 1, "color": color},
                fill="tonexty",
                fillcolor=f"rgba({255 if city == 'Madrid' else 30}, "
                f"{57 if city == 'Madrid' else 136}, "
                f"{53 if city == 'Madrid' else 229}, 0.15)",
                name=f"{city}: banda",
                hovertemplate="%{x}<br>Mínima: %{y:.1f} °C<extra></extra>",
            )
        )
        evolution_figure.add_trace(
            go.Scatter(
                x=city_data["month_name"],
                y=city_data["temp_avg"],
                mode="lines+markers",
                line={"width": 3, "color": color},
                name=f"{city}: media",
                hovertemplate="%{x}<br>Media: %{y:.1f} °C<extra></extra>",
            )
        )

    evolution_figure.update_layout(
        title="Temperaturas máximas, medias y mínimas por mes",
        xaxis_title="Mes",
        yaxis_title="Temperatura (°C)",
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.22},
        height=550,
    )
    st.plotly_chart(evolution_figure, use_container_width=True)

    average_temperature = evolution_data.groupby("city")["temp_avg"].mean()
    wider_range_city = (
        evolution_data.assign(range=(evolution_data["temp_max"] - evolution_data["temp_min"]))
        .groupby("city")["range"]
        .mean()
        .idxmax()
    )
    warmer_city = average_temperature.idxmax()
    st.markdown(
        f"""
        **Interpretación:** La línea central representa la temperatura media mensual
        histórica y la banda muestra la variación entre máximas y mínimas. En este
        conjunto, **{warmer_city}** presenta una temperatura media global más alta.
        **{wider_range_city}** muestra, de media, una banda térmica mensual más amplia.
        """
    )

    # Radar climático: se normalizan ambos indicadores para superponerlos en una escala 0-100.
    st.subheader("Perfil climático mensual")
    radar_data = (
        df_total.groupby(["city", "month"], as_index=False)
        .agg(
            temperature=("metrics.temperature.avg", "mean"),
            precipitation=("metrics.precipitation.avg", "mean"),
        )
        .sort_values("month")
    )
    radar_data["month_name"] = radar_data["month"].apply(
        lambda month: calendar.month_name[month]
    )

    for metric in ["temperature", "precipitation"]:
        minimum = radar_data[metric].min()
        maximum = radar_data[metric].max()
        radar_data[f"{metric}_normalized"] = (
            (radar_data[metric] - minimum) / (maximum - minimum) * 100
            if maximum != minimum
            else 0
        )

    radar_figure = go.Figure()

    for city in ["Madrid", "Londres"]:
        city_data = radar_data[radar_data["city"] == city]
        color = CITY_COLORS[city]

        radar_figure.add_trace(
            go.Scatterpolar(
                r=city_data["temperature_normalized"].tolist(),
                theta=city_data["month_name"].tolist(),
                fill="toself",
                fillcolor=f"rgba({255 if city == 'Madrid' else 30}, "
                f"{57 if city == 'Madrid' else 136}, "
                f"{53 if city == 'Madrid' else 229}, 0.12)",
                line={"color": color, "width": 3},
                name=f"{city}: temperatura",
                customdata=city_data["temperature"].round(1),
                hovertemplate="%{theta}<br>Temperatura: %{customdata:.1f} °C<extra></extra>",
            )
        )
        radar_figure.add_trace(
            go.Scatterpolar(
                r=city_data["precipitation_normalized"].tolist(),
                theta=city_data["month_name"].tolist(),
                fill="toself",
                fillcolor="rgba(128, 128, 128, 0.05)",
                line={"color": color, "width": 2, "dash": "dot"},
                name=f"{city}: precipitación",
                customdata=city_data["precipitation"].round(1),
                hovertemplate="%{theta}<br>Precipitación: %{customdata:.1f} mm<extra></extra>",
            )
        )

    radar_figure.update_layout(
        title="Perfil climático normalizado (0-100)",
        polar={
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "title": "Valor relativo",
            }
        },
        template="plotly_white",
        legend={"orientation": "h", "y": -0.15},
        height=650,
    )
    st.plotly_chart(radar_figure, use_container_width=True)

    warmest_months = {}
    wettest_months = {}
    for city in ["Madrid", "Londres"]:
        city_data = radar_data[radar_data["city"] == city]
        warmest_months[city] = city_data.loc[
            city_data["temperature"].idxmax(), "month_name"
        ]
        wettest_months[city] = city_data.loc[
            city_data["precipitation"].idxmax(), "month_name"
        ]

    st.markdown(
        f"""
        **Interpretación:** Las curvas continuas representan temperatura media y las
        punteadas representan precipitación, ambas normalizadas de 0 a 100 para
        poder compararlas en un mismo radar. Madrid alcanza su mes más cálido en
        **{warmest_months['Madrid']}** y su mes más lluvioso en
        **{wettest_months['Madrid']}**. Londres alcanza su mes más cálido en
        **{warmest_months['Londres']}** y su mes más lluvioso en
        **{wettest_months['Londres']}**.
        """
    )

except Exception as error:
    st.error(f"Error al cargar o crear el dashboard: {error}")

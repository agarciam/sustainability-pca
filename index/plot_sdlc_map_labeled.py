
"""Plot the SDLC index across Mexico's 32 states.

Input:
    sdlc_index.csv

Requirements:
    pip install pandas geopandas matplotlib requests

Outputs:
    sdlc_mexico.png
    sdlc_mexico.pdf
"""

from pathlib import Path
import re
import unicodedata

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd
import requests

from matplotlib import colormaps
from matplotlib.colors import Normalize


# --------------------------------------------------
# Configuration
# --------------------------------------------------

HERE = Path(__file__).resolve().parent

CSV_FILE = HERE / "sdlc_index.csv"
GEOJSON_FILE = HERE / "mexico_states_inegi.geojson"

INEGI_URL = "https://gaia.inegi.org.mx/wscatgeo/v2/geo/mgee/"

SHOW_LABELS = True
CMAP = "YlGnBu"

BORDER_COLOR = "black"
BORDER_WIDTH = 0.55

LABEL_SIZE = 7


# --------------------------------------------------
# Mexican states: INEGI codes and abbreviations
# --------------------------------------------------

STATES = [
    ("01", "Aguascalientes", "AGS"),
    ("02", "Baja California", "BC"),
    ("03", "Baja California Sur", "BCS"),
    ("04", "Campeche", "CAM"),
    ("05", "Coahuila de Zaragoza", "COA"),
    ("06", "Colima", "COL"),
    ("07", "Chiapas", "CHIS"),
    ("08", "Chihuahua", "CHIH"),
    ("09", "Ciudad de México", "CDMX"),
    ("10", "Durango", "DGO"),
    ("11", "Guanajuato", "GTO"),
    ("12", "Guerrero", "GRO"),
    ("13", "Hidalgo", "HGO"),
    ("14", "Jalisco", "JAL"),
    ("15", "México", "MEX"),
    ("16", "Michoacán de Ocampo", "MICH"),
    ("17", "Morelos", "MOR"),
    ("18", "Nayarit", "NAY"),
    ("19", "Nuevo León", "NL"),
    ("20", "Oaxaca", "OAX"),
    ("21", "Puebla", "PUE"),
    ("22", "Querétaro", "QRO"),
    ("23", "Quintana Roo", "QROO"),
    ("24", "San Luis Potosí", "SLP"),
    ("25", "Sinaloa", "SIN"),
    ("26", "Sonora", "SON"),
    ("27", "Tabasco", "TAB"),
    ("28", "Tamaulipas", "TAM"),
    ("29", "Tlaxcala", "TLAX"),
    ("30", "Veracruz de Ignacio de la Llave", "VER"),
    ("31", "Yucatán", "YUC"),
    ("32", "Zacatecas", "ZAC"),
]

STATE_ABBR = {
    code: abbreviation
    for code, _, abbreviation in STATES
}


# --------------------------------------------------
# Label positions
# --------------------------------------------------

# Offsets are measured in points.
# States absent from this dictionary retain labels
# at their geographic positions.

LABEL_OFFSETS = {
    "01": (0, 19),       # Aguascalientes
    "06": (-20, -16),    # Colima
    "09": (32, -20),     # CDMX
    "11": (-12, -17),    # Guanajuato
    "17": (-5, -10),    # Morelos
    "21": (35, -15),     # Puebla
    "22": (19, 15),      # Queretaro
    "29": (35, 19),      # Tlaxcala
}

# Hidalgo (13) and Estado de Mexico (15)
# have no offsets and remain inside their states.


# --------------------------------------------------
# Normalize state names
# --------------------------------------------------

def normalize(text):

    text = unicodedata.normalize(
        "NFKD",
        str(text).strip().lower()
    )

    text = "".join(
        c for c in text
        if not unicodedata.combining(c)
    )

    return " ".join(text.split())


STATE_LOOKUP = {}

for code, name, abbreviation in STATES:
    STATE_LOOKUP[normalize(name)] = code
    STATE_LOOKUP[normalize(abbreviation)] = code

STATE_LOOKUP.update({
    "estado de mexico": "15",
    "mexico state": "15",
    "distrito federal": "09",
    "mexico city": "09",
    "coahuila": "05",
    "michoacan": "16",
    "veracruz": "30",
})


def state_code(label):

    label = normalize(label)

    if re.fullmatch(r"\d{1,2}", label):
        return label.zfill(2)

    return STATE_LOOKUP.get(label)


# --------------------------------------------------
# Load SDLC index
# --------------------------------------------------

def load_index():

    data = pd.read_csv(CSV_FILE)

    if "SDLC_index" not in data.columns:
        raise ValueError(
            "CSV must contain an SDLC_index column."
        )

    possible_columns = [
        "state", "State",
        "estado", "Estado",
        "entidad", "Entidad",
        "state_abbreviation",
        "Unnamed: 0",
        "cve_ent",
        "code",
    ]

    state_column = next(
        (c for c in possible_columns if c in data.columns),
        None
    )

    if state_column is None:
        state_column = next(
            (c for c in data.columns if c != "SDLC_index"),
            None
        )

    if state_column is None:
        raise ValueError("Missing state column.")

    data["code"] = data[state_column].map(state_code)

    if data["code"].isna().any():
        unknown = data.loc[
            data["code"].isna(), state_column
        ].tolist()

        raise ValueError(
            f"Unknown state names: {unknown}"
        )

    if data["code"].duplicated().any():
        raise ValueError("Duplicate states in CSV.")

    data["SDLC_index"] = pd.to_numeric(
        data["SDLC_index"],
        errors="raise"
    )

    if data["SDLC_index"].isna().any():
        raise ValueError("Missing index values.")

    if not data["SDLC_index"].between(0, 100).all():
        raise ValueError(
            "SDLC_index must be between 0 and 100."
        )

    if set(data["code"]) != set(STATE_ABBR):
        missing = sorted(
            set(STATE_ABBR) - set(data["code"])
        )

        raise ValueError(
            f"Missing states: {missing}"
        )

    return data[["code", "SDLC_index"]]


# --------------------------------------------------
# Load official geographic boundaries
# --------------------------------------------------

def load_boundaries():

    if not GEOJSON_FILE.exists():

        print("Downloading INEGI state boundaries...")

        try:
            response = requests.get(
                INEGI_URL,
                timeout=(20, 180)
            )

            response.raise_for_status()

            geojson = response.json()

            if len(geojson.get("features", [])) != 32:
                raise ValueError(
                    "Expected 32 state polygons."
                )

            GEOJSON_FILE.write_bytes(response.content)

        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                "Could not download INEGI GeoJSON. "
                "Place the file manually in the script directory."
            ) from exc

    states = gpd.read_file(GEOJSON_FILE)

    if len(states) != 32:
        raise ValueError(
            f"Expected 32 geometries, found {len(states)}."
        )

    columns = {
        col.lower(): col
        for col in states.columns
    }

    key = columns.get("cve_ent") or columns.get("cvegeo")

    if key is None:
        raise ValueError(
            f"Missing state code. Fields: {list(states.columns)}"
        )

    states["code"] = (
        states[key]
        .astype(str)
        .str.extract(r"^\s*(\d{1,2})")[0]
        .str.zfill(2)
    )

    if states["code"].isna().any():
        raise ValueError("Missing geographic state codes.")

    if states["code"].duplicated().any():
        raise ValueError("Duplicate geographic state codes.")

    if states.crs is None:
        states = states.set_crs(epsg=4326)

    return states


# --------------------------------------------------
# Add state labels
# --------------------------------------------------

def add_state_labels(ax, geo):

    cmap = colormaps[CMAP]
    norm = Normalize(vmin=0, vmax=100)

    for _, state in geo.iterrows():

        code = state["code"]
        value = float(state["SDLC_index"])

        point = state.geometry.representative_point()

        offset = LABEL_OFFSETS.get(code, (0, 0))

        # Labels with displacement and leader lines
        if offset != (0, 0):

            ax.annotate(
                STATE_ABBR[code],
                xy=(point.x, point.y),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=LABEL_SIZE,
                fontweight="bold",
                color="#17212b",
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "fc": "white",
                    "ec": "none",
                    "alpha": 0.92
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": "black",
                    "lw": 0.6
                },
                zorder=5
            )

        # Labels directly inside states
        else:

            red, green, blue, _ = cmap(norm(value))

            brightness = (
                0.2126 * red
                + 0.7152 * green
                + 0.0722 * blue
            )

            color = (
                "white"
                if brightness < 0.52
                else "#17212b"
            )

            halo = (
                "#17212b"
                if color == "white"
                else "white"
            )

            ax.text(
                point.x,
                point.y,
                STATE_ABBR[code],
                fontsize=LABEL_SIZE,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                zorder=4,
                path_effects=[
                    pe.withStroke(
                        linewidth=1.7,
                        foreground=halo
                    )
                ]
            )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    index = load_index()
    states = load_boundaries()

    # Merge SDLC values with state polygons
    geo = states.merge(
        index,
        on="code",
        how="left",
        validate="one_to_one"
    )

    if geo["SDLC_index"].isna().any():
        raise ValueError(
            "Some states did not match the CSV."
        )

    # Mexico Lambert Conformal Conic projection
    geo = geo.to_crs(epsg=6372)

    # Figure
    fig, ax = plt.subplots(figsize=(13, 9))

    geo.plot(
        column="SDLC_index",
        cmap=CMAP,
        vmin=0,
        vmax=100,
        edgecolor=BORDER_COLOR,
        linewidth=BORDER_WIDTH,
        legend=True,
        legend_kwds={
            "label": "SDLC index (0–100)",
            "shrink": 0.65
        },
        ax=ax
    )

    if SHOW_LABELS:
        add_state_labels(ax, geo)

    ax.set_axis_off()

    fig.tight_layout()

    # Save PNG and PDF
    for ext in ("png", "pdf"):

        output = HERE / f"sdlc_mexico.{ext}"

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {output}")

    plt.show()


if __name__ == "__main__":
    main()

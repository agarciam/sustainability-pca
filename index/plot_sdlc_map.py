"""Plot the SDLC index for Mexico's 32 states from sdlc_index.csv.

Input CSV: a 'SDLC_index' column and a state column (e.g. 'state' or
'Unnamed: 0' created when a DataFrame index was exported). State labels
can be the Spanish names, the supplied abbreviations, or INEGI codes 01-32.

Requires: pip install pandas geopandas matplotlib requests
Run: python plot_sdlc_map.py
"""

from pathlib import Path
import re
import unicodedata

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
CSV_FILE = HERE / "sdlc_index.csv"
GEOJSON_FILE = HERE / "mexico_states_inegi.geojson"
INEGI_URL = "https://gaia.inegi.org.mx/wscatgeo/v2/geo/mgee/"
SHOW_LABELS = False  # True adds abbreviations (may overlap in central Mexico)

# Official INEGI state codes, names, and abbreviations used in your project.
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


def normalize(text):
    """Lowercase, remove accents, and collapse whitespace."""
    text = unicodedata.normalize("NFKD", str(text).strip().lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


STATE_LOOKUP = {}
for code, name, abbreviation in STATES:
    STATE_LOOKUP[normalize(name)] = code
    STATE_LOOKUP[normalize(abbreviation)] = code

STATE_LOOKUP.update({
    "estado de mexico": "15", "mexico state": "15",
    "distrito federal": "09", "mexico city": "09",
    "coahuila": "05", "michoacan": "16", "veracruz": "30",
})
STATE_ABBR = {code: abbreviation for code, _, abbreviation in STATES}


def state_code(label):
    """Convert an input name, abbreviation, or 01-32 code to INEGI code."""
    label = normalize(label)
    if re.fullmatch(r"\d{1,2}", label):
        return label.zfill(2)
    return STATE_LOOKUP.get(label)


def load_index():
    data = pd.read_csv(CSV_FILE)

    if "SDLC_index" not in data.columns:
        raise ValueError("CSV must contain a column named 'SDLC_index'.")

    possible_columns = [
        "state", "State", "estado", "Estado", "entidad", "Entidad",
        "state_abbreviation", "Unnamed: 0", "cve_ent",
    ]
    state_column = next((c for c in possible_columns if c in data.columns), None)
    if state_column is None:
        # DataFrame.to_csv() normally exports its index as the first column.
        state_column = next((c for c in data.columns if c != "SDLC_index"), None)
    if state_column is None:
        raise ValueError("CSV must also contain state names or abbreviations.")

    data["code"] = data[state_column].map(state_code)
    if data["code"].isna().any():
        unknown = data.loc[data["code"].isna(), state_column].tolist()
        raise ValueError(f"Unrecognized state labels in CSV: {unknown}")

    if data["code"].duplicated().any():
        duplicates = data.loc[data["code"].duplicated(False), state_column].tolist()
        raise ValueError(f"Duplicate states in CSV: {duplicates}")

    data["SDLC_index"] = pd.to_numeric(data["SDLC_index"], errors="raise")
    if data["SDLC_index"].isna().any():
        raise ValueError("CSV contains missing SDLC index values.")

    missing_codes = set(STATE_ABBR) - set(data["code"])
    if missing_codes:
        raise ValueError(f"Missing states in CSV (INEGI codes): {sorted(missing_codes)}")
    if not data["SDLC_index"].between(0, 100).all():
        raise ValueError("SDLC_index values must be in the range [0, 100].")

    return data[["code", "SDLC_index"]]


def load_boundaries():
    if not GEOJSON_FILE.exists():
        print("Downloading official state boundaries from INEGI...")
        try:
            response = requests.get(INEGI_URL, timeout=(20, 180))
            response.raise_for_status()
            geojson = response.json()
            if not isinstance(geojson, dict) or len(geojson.get("features", [])) != 32:
                raise ValueError("INEGI did not return 32 GeoJSON features.")
            GEOJSON_FILE.write_bytes(response.content)
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                "Could not download valid GeoJSON from INEGI. "
                f"Download it manually from {INEGI_URL} and save it as "
                f"'{GEOJSON_FILE.name}' beside this script."
            ) from exc

    states = gpd.read_file(GEOJSON_FILE)
    if len(states) != 32:
        raise ValueError(f"Expected 32 state geometries, found {len(states)}.")

    # INEGI's GeoJSON includes cve_ent; some versions include cvegeo instead.
    columns = {col.lower(): col for col in states.columns}
    key = columns.get("cve_ent") or columns.get("cvegeo")
    if key is None:
        raise ValueError(f"No INEGI state-code field in GeoJSON. Fields: {list(states.columns)}")

    states["code"] = (
        states[key].astype(str).str.extract(r"^\s*(\d{1,2})")[0].str.zfill(2)
    )
    if states["code"].isna().any() or states["code"].duplicated().any():
        raise ValueError("Invalid or duplicate INEGI state codes in GeoJSON.")
    if states.crs is None:
        states = states.set_crs(epsg=4326)  # GeoJSON geographic CRS
    return states


def main():
    index = load_index()
    states = load_boundaries()
    map_data = states.merge(index, on="code", how="left", validate="one_to_one")
    if map_data["SDLC_index"].isna().any():
        raise ValueError("Some INEGI polygons did not match the CSV.")

    # Mexico-wide projection, preserving a sensible national map shape.
    map_data = map_data.to_crs(epsg=6372)

    fig, ax = plt.subplots(figsize=(12, 8))
    map_data.plot(
        column="SDLC_index",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        edgecolor="white",
        linewidth=0.6,
        legend=True,
        legend_kwds={"label": "SDLC index (0–100)", "shrink": 0.65},
        ax=ax,
    )
    if SHOW_LABELS:
        for _, state in map_data.iterrows():
            pt = state.geometry.representative_point()
            ax.text(pt.x, pt.y, STATE_ABBR[state["code"]], ha="center", va="center", fontsize=6)

    #ax.set_title("Socioeconomic Development and Living Conditions", fontsize=14)
    ax.set_axis_off()
    fig.tight_layout()

    for extension in ("png", "pdf"):
        output = HERE / f"sdlc_mexico.{extension}"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


if __name__ == "__main__":
    main()

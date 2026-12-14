"""REAT GUI (beta test): input of one re-entry, DRAMA model editor, run of REAT and display of the results.

Start from the REAT folder with
    streamlit run gui.py
The GUI writes each run into output_data/gui/<date>_<scenario>/ and leaves
input_data/config.py and scenarios.xlsx unchanged. PyDrama writes its SARA project as
usual into input_data/scenarios/<scenario>/. The model editor changes objects.xml files
only when you save (with a backup) or saves them as an own model input_data/<name>/.
"""
import datetime as dt
import glob
import importlib.util
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(ROOT, "input_data")
GUI_RUNS = os.path.join(ROOT, "output_data", "gui")
RUNNER = os.path.join(ROOT, "scripts", "gui_runner.py")
COASTLINE = os.path.join(ROOT, "scripts", "gui_data", "coastline_110m.json")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.gui_i18n import DE  # noqa: E402
from scripts import gui_drama  # noqa: E402

# Plot style of the LEAT/REAT GUIs: open axes, light grid, Okabe-Ito colours
SERIES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#7B3294",
          "#882255", "#117733", "#AA4499", "#44AA99", "#999933", "#661100", "#6699CC", "#888888"]
FONT = "TeX Gyre Heros, Nimbus Sans, Helvetica, Arial, sans-serif"
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]

SCENARIO_COLUMNS = ["reentry_vehicle", "generic_model", "date", "altitude", "latitude", "longitude", "velocity",
                    "flight_path_angle", "heading_angle", "mass", "height", "length", "width", "c_b", "R_n",
                    "eta_sf", "ldr", "A_ref", "A_ref_axial"]
SCENARIO_UNITS = {"date": "YYYY-MM-DDThh:mm:ss", "altitude": "km", "latitude": "deg", "longitude": "deg",
                  "velocity": "km/s", "flight_path_angle": "deg", "heading_angle": "deg", "mass": "kg",
                  "height": "m", "length": "m", "width": "m", "c_b": "kg/m²", "R_n": "m", "eta_sf": "-",
                  "ldr": "-", "A_ref": "m²", "A_ref_axial": "m²"}
TRAJ_MODES = {
    "PyDrama": "DRAMA/SARA run of a DRAMA model (generic or own model)",
    "OwnDrama": "existing DRAMA/SARA results (folder named like the vehicle)",
    "Ballistic": "ballistic trajectory of an intact vehicle (NOx only)",
    "OwnBallistic": "own trajectory file of an intact vehicle (NOx only)",
    "OwnScarab": "existing SCARAB results",
    "OwnDebrisk": "existing DEBRISK results",
}
FRAGMENT_MODES = ("PyDrama", "OwnDrama", "OwnScarab", "OwnDebrisk")
EMISSION_TYPES = {"Emission_Indices": "Emission indices", "CEA": "NASA CEA", "Cantera": "Cantera"}
META_COLUMNS = {"Time [s]", "Altitude [km]", "Altitude [m]", "Lat [deg]", "Lon [deg]", "Velocity [km/s]",
                "Velocity [m/s]", "Downrange [km]", "Temp [K]", "Temp ab [K]", "Datetime", "date", "scenario",
                "reentry_vehicle", "d_m [kg]", "total_sum_emissions", "total_sum_species", "Mass [kg]",
                "ReferenceArea [m^2]", "ObjectID", "ObjectName", "Part", "Material", "Phase"}
SIGNATURE_KEYS = ["traj_inp_data", "calculate_emissions", "use_emission_indices", "use_nasa_cea", "use_cantera",
                  "calculate_nox", "compress_data"]

st.set_page_config(page_title="REAT (GUI beta)", layout="wide")


# ---------------------------------------------------------------- language, theme
def T(text, **kw):
    """Text in the chosen language (English or German); kw fills {placeholders}."""
    if st.session_state.get("lang") == "Deutsch":
        text = DE.get(text, text)
    return text.format(**kw) if kw else text


def dark():
    try:
        return st.context.theme.type == "dark" or st.get_option("theme.base") == "dark"
    except Exception:
        return False


def ink():
    if dark():
        return dict(fg="#FAFAFA", grid="rgba(255, 255, 255, 0.16)", bg="#0E1117", coast="#6b7885")
    return dict(fg="black", grid="rgba(0, 0, 0, 0.14)", bg="white", coast="#b5bec7")


def base_layout(fig, xtitle, ytitle, height=400, xlog=False):
    k = ink()
    axis = dict(showline=True, linecolor=k["fg"], linewidth=0.8, mirror=False, ticks="outside", tickcolor=k["fg"],
                ticklen=4, tickwidth=0.8, showgrid=True, gridcolor=k["grid"], gridwidth=0.5, zeroline=False,
                title_font=dict(size=14), tickfont=dict(size=13), exponentformat="power")
    fig.update_layout(template="none", height=height, margin=dict(l=70, r=20, t=30, b=55),
                      font=dict(family=FONT, size=13, color=k["fg"]), hovermode="closest",
                      paper_bgcolor=k["bg"], plot_bgcolor=k["bg"],
                      legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0))
    fig.update_xaxes(title=xtitle, type="log" if xlog else "linear", **axis)
    fig.update_yaxes(title=ytitle, **axis)
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def beta_note():
    st.warning(T("Beta test: the GUI is new in REAT V1.1.0 and still in testing. The results come from the same "
                 "REAT code as python main.py; please check important results against a main.py run."), icon="⚠️")


# ---------------------------------------------------------------- input data
@st.cache_resource
def load_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from scripts import config_compat  # noqa: F401
        from input_data import config
    return config


@st.cache_data
def read_scenarios(path, mtime):
    return pd.read_excel(path, sheet_name="scenarios", index_col=0)


@st.cache_data
def emission_index_methods(mtime):
    df = pd.read_excel(os.path.join(INPUT, "emission_indices.xlsx"), sheet_name="Emission_Indices")
    return sorted(df["method"].dropna().astype(str).unique())


@st.cache_data
def coastlines():
    with open(COASTLINE, encoding="utf-8") as f:
        return json.load(f)["lines"]


def input_files(pattern):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(INPUT, pattern)))


def parse_numbers(text):
    return [float(v) for v in re.split(r"[,; ]+", str(text).strip()) if v]


def model_names():
    """Generic and own DRAMA models (folders input_data/<name>/SARA/REENTRY/input/objects.xml)."""
    return [k for k in gui_drama.model_files(INPUT) if not k.startswith("scenarios/")]


def cea_installed(cfg, backend):
    folder = getattr(cfg, "cea_open_folder_path", "NASA_CEA/open/") if backend == "open" else cfg.nasa_cea_folder_path
    exe = ("cea.exe" if os.name == "nt" else "cea") if backend == "open" else cfg.nasa_cea_exe
    return all(os.path.isfile(os.path.join(ROOT, folder, f)) for f in (exe, "thermo.lib", "trans.lib"))


# ---------------------------------------------------------------- runs
def run_folders():
    return sorted([p for p in glob.glob(os.path.join(GUI_RUNS, "*")) if os.path.isdir(p)], reverse=True)


def variants(folder):
    study = os.path.join(folder, "study.json")
    if os.path.exists(study):
        with open(study, encoding="utf-8") as f:
            d = json.load(f)
        out = {v["label"]: os.path.join(folder, v["folder"]) for v in d.get("variants", [])}
        out = {k: p for k, p in out.items() if os.path.isdir(p)}
        if out:
            return out
    return {"": folder}


def emission_files(folder):
    files = {}
    for path in sorted(glob.glob(os.path.join(folder, "emissions", "EMIS_*.csv"))):
        name = re.sub(r"\(\d+\)$", "", os.path.basename(path)[5:-4])
        name = re.sub(r"_xab_[0-9_m]+$", "", name)
        for key, label in EMISSION_TYPES.items():
            if name.endswith("_" + key) or name.endswith("_Emission_Factor") and key == "Emission_Indices":
                scen = name[:-len(key) - 1] if name.endswith("_" + key) else name[:-len("_Emission_Factor")]
                files[(scen, label)] = path
    return files


def trajectory_file(folder):
    for pattern in ("TRAJ_RAW_*.csv", "TRAJ_COMP_*.csv", "TRAJ_*.csv"):
        found = sorted(glob.glob(os.path.join(folder, "trajectory", pattern)))
        if found:
            return found[0]
    return None


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def new_run_folder(scenario_name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", scenario_name)
    return os.path.join(GUI_RUNS, dt.datetime.now().strftime("%Y-%m-%d_%H%M%S") + "_" + name)


def start_run(scenario_name, scenario_row, settings, user_trajectory, folder):
    os.makedirs(folder, exist_ok=True)
    df = pd.DataFrame([scenario_row], index=pd.Index([scenario_name], name="scenario"))
    df["note"] = "REAT GUI"
    df.to_excel(os.path.join(folder, "scenarios.xlsx"), sheet_name="scenarios")
    if user_trajectory is not None:
        user_trajectory.to_csv(os.path.join(folder, "user_trajectory.csv"), index=False)
    with open(os.path.join(folder, "run_settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    return folder


def kill_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run_reat(folder, log_box):
    """Runs REAT for one run folder and streams the log; stopping the GUI script stops REAT too."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    lines, proc, code, t0 = [], None, None, time.time()
    try:
        with open(os.path.join(folder, "run.log"), "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", RUNNER, folder], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            out = queue.Queue()
            threading.Thread(target=lambda: [out.put(x) for x in proc.stdout] + [out.put(None)], daemon=True).start()
            while True:
                try:
                    line = out.get(timeout=0.5)
                except queue.Empty:
                    log_box.code("\n".join(lines[-40:]) or "...", language=None)
                    continue
                if line is None:
                    break
                line = strip_ansi(line.rstrip())
                log.write(line + "\n")
                lines.append(line)
                log_box.code("\n".join(lines[-40:]), language=None)
            proc.wait()
            code = proc.returncode
    finally:
        if proc is not None and proc.poll() is None:
            kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            for _ in range(10):     # NASA CEA working files of this run in the REAT folder
                left = [p for pattern in ("thermo.lib", "trans.lib", "*.inp", "*.out", "*.plt")
                        for p in glob.glob(os.path.join(ROOT, pattern)) if os.path.getmtime(p) >= t0 - 1]
                for path in left:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                if not left:
                    break
                time.sleep(0.3)
        with open(os.path.join(folder, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump({"seconds": round(time.time() - t0, 1), "returncode": code, "cancelled": code is None,
                       "finished": dt.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    return code


def signature(conf):
    return {k: conf.get(k) for k in SIGNATURE_KEYS}


def estimate_runtime(sig, n_runs):
    """Median run time of earlier finished GUI runs with the same switches, times the number of runs."""
    times = []
    for path in glob.glob(os.path.join(GUI_RUNS, "**", "run_settings.json"), recursive=True):
        folder = os.path.dirname(path)
        try:
            with open(path, encoding="utf-8") as f:
                if signature(json.load(f).get("config", {})) != sig:
                    continue
            with open(os.path.join(folder, "run_info.json"), encoding="utf-8") as f:
                info = json.load(f)
            if info.get("returncode") == 0 and info.get("seconds"):
                times.append(info["seconds"])
        except Exception:
            continue
    return (float(np.median(times)) * n_runs, len(times)) if times else (None, 0)


def duration(seconds):
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def folder_zip(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, names in os.walk(folder):
            for name in names:
                path = os.path.join(base, name)
                z.write(path, os.path.relpath(path, os.path.dirname(folder)))
    return buf.getvalue()


# ---------------------------------------------------------------- input page
def scenario_tab(cfg):
    files = input_files("scenario*.xlsx")
    c1, c2 = st.columns(2)
    scen_file = c1.selectbox(T("Scenario file (input_data)"), files,
                             index=files.index(cfg.file_name_scenarios) if cfg.file_name_scenarios in files else 0)
    path = os.path.join(INPUT, scen_file)
    df = read_scenarios(path, os.path.getmtime(path))
    names = list(df.index)
    preferred = next((n for n in getattr(cfg, "user_defined_scenarios", []) if n in names), names[0])
    name = c2.selectbox(T("Template scenario"), names, index=names.index(preferred))
    st.caption(T("The values of the template can be changed for this run; the scenario file itself is not changed."))
    run_name = st.text_input(T("Scenario name of the run"), value=str(name), key=f"run_name_{name}")
    row = df.loc[name]
    table = pd.DataFrame({"value": [("" if pd.isna(row.get(c)) else str(row.get(c))) for c in SCENARIO_COLUMNS],
                          "unit": [SCENARIO_UNITS.get(c, "") for c in SCENARIO_COLUMNS]}, index=SCENARIO_COLUMNS)
    edited = st.data_editor(table, key=f"scen_{scen_file}_{name}", width="stretch", height=36 * 20,
                            disabled=["unit"], column_config={"value": st.column_config.TextColumn(T("value"))})
    scenario = {}
    for col in SCENARIO_COLUMNS:
        text = str(edited.loc[col, "value"]).strip()
        if text in ("", "nan", "None"):
            scenario[col] = np.nan
        elif col in ("reentry_vehicle", "generic_model", "date"):
            scenario[col] = text
        else:
            try:
                scenario[col] = float(text)
            except ValueError:
                scenario[col] = text
    if pd.notna(row.get("note")):
        st.caption(T("Note of the template: {n}", n=row.get("note")))
    return run_name.strip() or str(name), scenario


def trajectory_tab(cfg, scenario):
    conf = {}
    modes = list(TRAJ_MODES)
    mode = st.radio(T("Trajectory input"), modes, index=modes.index(cfg.traj_inp_data) if cfg.traj_inp_data in modes else 0,
                    format_func=lambda m: f"{m}: {T(TRAJ_MODES[m])}")
    conf["traj_inp_data"] = mode
    user_df = None
    if mode == "PyDrama":
        models = model_names()
        current = scenario.get("generic_model")
        st.markdown(T("**DRAMA model** (column generic_model of the scenario): {m}",
                      m=current if isinstance(current, str) else T("none")))
        if isinstance(current, str) and current not in models:
            st.error(T("Model {m} not found in input_data. Available: {a}", m=current, a=", ".join(models)))
        st.caption(T("Change the model in the scenario table (tab 1) or edit/create models in the window 'DRAMA model'. "
                     "GM1/GM2 models are scaled to mass and size of the scenario; F9 and own models are used as they are."))
        c1, c2 = st.columns(2)
        conf["fragmentation_altitude"] = c1.number_input(T("Break-up altitude GM1/GM2 [m]"), value=float(cfg.fragmentation_altitude), step=500.0)
        conf["fragmentation_altitude_f9"] = c2.number_input(T("Break-up altitude F9 [m]"), value=float(cfg.fragmentation_altitude_f9), step=500.0)
        conf["heat_flux_scaling"] = c1.number_input(T("Heat flux scaling [-]"), value=float(cfg.heat_flux_scaling), step=0.05)
        conf["reflectivity_coefficient"] = c2.number_input(T("Reflectivity coefficient [-]"), value=float(cfg.reflectivity_coefficient), step=0.1)
        conf["drama_materials"] = c1.selectbox(T("SARA material data"), ["default", "input_data"],
                                               index=["default", "input_data"].index(cfg.drama_materials),
                                               format_func=lambda v: {"default": T("materials.xml of the DRAMA installation"),
                                                                      "input_data": "input_data/materials.xml"}[v])
        if importlib.util.find_spec("drama") is None:
            st.error(T("The DRAMA python package is not installed (see README, DRAMA 4.x or 3.x)."))
    elif mode == "Ballistic":
        c1, c2 = st.columns(2)
        conf["delta_t"] = c1.number_input(T("Time step [s]"), value=float(cfg.delta_t), min_value=0.01, step=0.5)
        conf["t_max"] = c2.number_input(T("Maximum simulation time [s]"), value=float(cfg.t_max), step=50.0)
        options = [None, "altitude", "time"]
        conf["aero_schedule_basis"] = c1.selectbox(T("Angle of attack schedule (aero_data.xlsx)"), options,
                                                   index=options.index(cfg.aero_schedule_basis) if cfg.aero_schedule_basis in options else 0,
                                                   format_func=lambda v: T("none (c_b, ldr of the scenario)") if v is None else v)
    elif mode == "OwnBallistic":
        st.caption(T("CSV with the columns of input_data/example_trajectory_ballistic.csv: Time [s], date, Altitude [m], "
                     "Altitude [km], Lat [deg], Lon [deg], Velocity [m/s], ReferenceArea [m^2]."))
        up = st.file_uploader(T("Own trajectory (CSV)"), type=["csv"])
        user_df = pd.read_csv(up) if up is not None else pd.read_csv(os.path.join(ROOT, cfg.file_name_ext_trajectory))
        st.caption(T("Uploaded file") if up is not None else T("Example file {f}", f=cfg.file_name_ext_trajectory))
        st.dataframe(user_df.head(8), width="stretch")
    else:
        vehicle = scenario.get("reentry_vehicle")
        st.info(T("{m} reads existing results of the vehicle '{v}' (see README); the paths are set in config.py.",
                  m=mode, v=vehicle))
    if mode in FRAGMENT_MODES:
        c1, c2, c3 = st.columns(3)
        conf["material_source"] = c1.selectbox(T("Material of the components"), ["name", "model"],
                                               index=["name", "model"].index(cfg.material_source),
                                               format_func=lambda v: {"name": T("from the name behind ' - '"),
                                                                      "model": T("from the simulation model")}[v])
        conf["compress_data"] = c2.checkbox(T("Compress the trajectory"), value=bool(cfg.compress_data))
        conf["compress_interval"] = c3.number_input(T("Compression interval [km]"), value=float(cfg.compress_interval),
                                                    min_value=0.1, step=0.5, disabled=not conf["compress_data"])
    return conf, user_df


def emission_tab(cfg, mode):
    conf = {}
    conf["calculate_emissions"] = st.checkbox(T("Calculate emissions"), value=bool(cfg.calculate_emissions))
    fragments = mode in FRAGMENT_MODES
    if not fragments:
        st.info(T("Ballistic and OwnBallistic: REAT computes the air NOx of the intact vehicle (method below)."))
    c1, c2 = st.columns(2)
    ei_path = os.path.join(INPUT, "emission_indices.xlsx")
    methods = emission_index_methods(os.path.getmtime(ei_path))
    conf["use_emission_indices"] = c1.checkbox(T("Emission indices"), value=bool(cfg.use_emission_indices), disabled=not fragments)
    conf["emission_index_method"] = c1.selectbox(T("Emission index method"), methods,
                                                 index=methods.index(cfg.emission_index_method) if cfg.emission_index_method in methods else 0,
                                                 disabled=not conf["use_emission_indices"])
    conf["use_nasa_cea"] = c2.checkbox(T("NASA CEA material combustion"), value=bool(cfg.use_nasa_cea), disabled=not fragments)
    backends = ["open", "fcea2"]
    conf["cea_backend"] = c2.selectbox(T("NASA CEA program"), backends,
                                       index=backends.index(getattr(cfg, "cea_backend", "open")),
                                       format_func=lambda b: {"open": T("open-source NASA CEA v3.3.4"), "fcea2": "FCEA2.exe"}[b])
    conf["use_cantera"] = c2.checkbox(T("Cantera material combustion (preliminary)"), value=bool(cfg.use_cantera), disabled=not fragments)
    c1, c2, c3 = st.columns(3)
    conf["calculate_nox"] = c1.checkbox(T("Air NOx (shock)"), value=bool(cfg.calculate_nox))
    conf["nox_method"] = c1.selectbox(T("NOx method"), ["nasa_cea", "cantera"], index=["nasa_cea", "cantera"].index(cfg.nox_method))
    xab = c2.text_input(T("x_ab (several values: one run each)"), value=f"{cfg.x_ab:g}")
    try:
        conf["x_ab_values"] = parse_numbers(xab) or [float(cfg.x_ab)]
    except ValueError:
        st.error(T("x_ab: numbers separated by commas"))
        conf["x_ab_values"] = [float(cfg.x_ab)]
    factors = ["roberts_lam", "roberts_turb", "eckert_lam", "eckert_turb", "mix_temperature", "isentropic"]
    tf = cfg.temp_factor if cfg.temp_factor in factors else "roberts_lam"
    conf["temp_factor"] = c3.selectbox(T("Combustion temperature"), factors, index=factors.index(tf))
    with st.expander(T("NASA CEA problems")):
        c1, c2, c3 = st.columns(3)
        conf["problem_material_combustion"] = c1.selectbox(T("Material combustion"), ["tp", "hp"],
                                                           index=["tp", "hp"].index(cfg.problem_material_combustion))
        conf["problem_hotgas_calculation"] = c2.selectbox(T("Hot gas (air)"), ["shock", "tp", "hp"],
                                                          index=["shock", "tp", "hp"].index(cfg.problem_hotgas_calculation))
        wake = c3.text_input(T("Wake temperature [K] (empty: off)"),
                             value="" if cfg.material_wake_temperature is None else f"{cfg.material_wake_temperature:g}")
        try:
            conf["material_wake_temperature"] = float(wake) if wake.strip() else None
        except ValueError:
            st.error(T("Wake temperature: number or empty"))
            conf["material_wake_temperature"] = cfg.material_wake_temperature
    return conf


def check_inputs(cfg, name, scenario, traj, em, user_df):
    """[(level, text)]: level 'error' blocks the run, 'warning' and 'ok' are shown."""
    out = []
    mode = traj["traj_inp_data"]
    if not re.match(r"^[A-Za-z0-9_.-]+$", name):
        out.append(("error", T("Scenario name: only letters, digits, '_', '-' and '.'")))
    try:
        pd.to_datetime(scenario.get("date"))
    except Exception:
        out.append(("error", T("date is no valid date (YYYY-MM-DDThh:mm:ss)")))
    if mode in ("PyDrama", "Ballistic"):
        need = ["altitude", "latitude", "longitude", "velocity", "flight_path_angle", "heading_angle"]
        if mode == "Ballistic":
            need += ["mass", "c_b", "R_n", "eta_sf", "ldr"]
        missing = [c for c in need if not isinstance(scenario.get(c), float) or pd.isna(scenario.get(c))]
        if missing:
            out.append(("error", T("Missing or non-numeric scenario values: {m}", m=", ".join(missing))))
    if mode == "PyDrama":
        gm = scenario.get("generic_model")
        if not isinstance(gm, str) or gm not in model_names():
            out.append(("error", T("generic_model {m} is no DRAMA model in input_data", m=gm)))
        if gm in ("GM1_Tumbling", "GM2_Tumbling", "GM1_Fixed", "GM2_Fixed"):
            missing = [c for c in ("mass", "height", "length", "width") if pd.isna(scenario.get(c))]
            if missing:
                out.append(("error", T("GM1/GM2 are scaled: scenario needs {m}", m=", ".join(missing))))
        if importlib.util.find_spec("drama") is None:
            out.append(("error", T("DRAMA python package not installed")))
    if mode == "OwnBallistic" and user_df is not None:
        need = ["Time [s]", "date", "Altitude [m]", "Altitude [km]", "Lat [deg]", "Lon [deg]", "Velocity [m/s]"]
        missing = [c for c in need if c not in user_df.columns]
        if missing:
            out.append(("error", T("Own trajectory: missing columns {m}", m=", ".join(missing))))
    if em["calculate_emissions"]:
        fragments = mode in FRAGMENT_MODES
        uses_cea = (fragments and em["use_nasa_cea"]) or (em["calculate_nox"] and em["nox_method"] == "nasa_cea")
        if uses_cea and not cea_installed(cfg, em["cea_backend"]):
            out.append(("error", T("NASA CEA ({b}) not found, see README", b=em["cea_backend"])))
        if fragments and not (em["use_emission_indices"] or em["use_nasa_cea"] or em["use_cantera"]):
            out.append(("warning", T("No emission method chosen: only the trajectory is calculated")))
        if fragments and em["use_nasa_cea"] and em["use_cantera"]:
            out.append(("warning", T("NASA CEA and Cantera both on: two emission results")))
    if not [o for o in out if o[0] == "error"]:
        out.append(("ok", T("Inputs complete")))
    return out


def run_tab(cfg, name, scenario, traj, user_df, em):
    xab_values = em["x_ab_values"]
    st.markdown(f"**{T('Scenario')}:** {name} ({scenario.get('reentry_vehicle')}, {scenario.get('date')})")
    st.markdown(f"**{T('Trajectory')}:** {traj['traj_inp_data']}")
    methods = [lab for lab, on in [(T("emission indices"), em["use_emission_indices"]), ("NASA CEA", em["use_nasa_cea"]),
                                   ("Cantera", em["use_cantera"])] if on and traj["traj_inp_data"] in FRAGMENT_MODES]
    if em["calculate_nox"]:
        methods.append(T("air NOx ({m})", m=em["nox_method"]))
    st.markdown(f"**{T('Emissions')}:** " + (", ".join(methods) if em["calculate_emissions"] and methods else T("none")))
    if len(xab_values) > 1:
        st.markdown(T("**Runs:** {n} (x_ab = {v}), compared in the result window", n=len(xab_values),
                      v=", ".join(f"{x:g}" for x in xab_values)))
    checks = check_inputs(cfg, name, scenario, traj, em, user_df)
    for level, text in checks:
        {"error": st.error, "warning": st.warning, "ok": st.success}[level](text)
    errors = any(level == "error" for level, _ in checks)

    conf_base = {**traj, **{k: v for k, v in em.items() if k != "x_ab_values"}}
    est, n_ref = estimate_runtime(signature(conf_base), len(xab_values))
    st.caption(T("Estimated run time: about {d} (median of {n} earlier GUI runs with the same settings).", d=duration(est), n=n_ref)
               if est is not None else T("Run time estimate: no earlier GUI run with the same settings yet."))
    if st.session_state.pop("cancelled", False):
        st.warning(T("Run cancelled; the run folder holds the results up to then."))
    if not st.button(T("Run REAT"), type="primary", disabled=errors):
        return
    multi = len(xab_values) > 1
    parent = new_run_folder(name)
    os.makedirs(parent, exist_ok=True)
    runs = [{"label": f"x_ab = {x:g}", "folder": f"x_ab_{x:g}", "x_ab": x} for x in xab_values]
    if multi:
        with open(os.path.join(parent, "study.json"), "w", encoding="utf-8") as f:
            json.dump({"scenario": name, "parameter": "x_ab", "values": xab_values,
                       "variants": [{"label": r["label"], "folder": r["folder"]} for r in runs]}, f, indent=2)
    st.info(T("Run folder: {f}", f=os.path.relpath(parent, ROOT)))
    st.button(T("Cancel run"), key="cancel_run", icon=":material/stop_circle:",
              on_click=lambda: st.session_state.update(cancelled=True))
    ok, code, t0 = True, None, time.time()
    with st.status(T("REAT is running ..."), expanded=True) as status:
        for i, run in enumerate(runs, start=1):
            folder = os.path.join(parent, run["folder"]) if multi else parent
            settings = {"config": {**conf_base, "x_ab": run["x_ab"]}, "use_user_trajectory": user_df is not None}
            start_run(name, scenario, settings, user_df, folder)
            if multi:
                status.update(label=T("REAT is running: {lab} ({i}/{n}) ...", lab=run["label"], i=i, n=len(runs)))
            code = run_reat(folder, st.empty())
            ok = code == 0 and (bool(emission_files(folder)) or not em["calculate_emissions"])
            if not ok:
                break
        status.update(label=T("REAT finished ({d})", d=duration(time.time() - t0)) if ok else
                      T("REAT stopped (exit code {c}) or wrote no emission file, see the log", c=code),
                      state="complete" if ok else "error")
    if ok:
        st.session_state["result_folder"] = parent
        st.session_state["goto"] = "Results"
        st.rerun()


def input_page():
    cfg = load_config()
    st.title(T("REAT: Re-entry Emission Assessment Tool"))
    beta_note()
    st.caption(T("Choose a re-entry, the trajectory and emission settings and start the run. "
                 "Values not shown here keep their value from input_data/config.py."))
    t1, t2, t3, t4 = st.tabs([T("1 Scenario"), T("2 Trajectory"), T("3 Emissions"), T("4 Run")])
    with t1:
        name, scenario = scenario_tab(cfg)
    with t2:
        traj, user_df = trajectory_tab(cfg, scenario)
    with t3:
        em = emission_tab(cfg, traj["traj_inp_data"])
    with t4:
        run_tab(cfg, name, scenario, traj, user_df, em)


# ---------------------------------------------------------------- DRAMA model page
def model_figure(objects, highlight=None):
    k = ink()
    fig = go.Figure()
    for i, (_, r) in enumerate(objects.iterrows()):
        mesh = gui_drama.primitive_mesh(r)
        if mesh is None:
            continue
        verts, tris = mesh
        i_, j_, k_ = zip(*tris)
        color = str(r.get("color") or "#808080")
        if color.upper() == "#808080":
            color = SERIES[i % len(SERIES)]
        sel = highlight is None or r["name"] == highlight
        fig.add_trace(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=i_, j=j_, k=k_, color=color,
                                opacity=0.9 if sel else 0.15, flatshading=True, name=str(r["name"]),
                                showlegend=True, hovertemplate=(f"<b>{r['name']}</b><br>{r['shape']}, {r['material']}"
                                                                f"<br>{r['mass']:.4g} kg<extra></extra>")))
    axis = dict(showbackground=False, gridcolor=k["grid"], zerolinecolor=k["grid"], color=k["fg"])
    fig.update_layout(scene=dict(xaxis=dict(title="x [m] (flight direction)", **axis), yaxis=dict(title="y [m]", **axis),
                                 zaxis=dict(title="z [m] (zenith)", **axis), aspectmode="data",
                                 camera=dict(eye=dict(x=1.2, y=-1.6, z=0.9))),
                      height=560, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor=k["bg"],
                      font=dict(family=FONT, size=13, color=k["fg"]), legend=dict(itemsizing="constant"))
    return fig


def model_page():
    st.title(T("DRAMA model (objects.xml)"))
    beta_note()
    st.caption(T("View and edit the components of a DRAMA/SARA model. The 3D view is schematic: cylinders, cones and rings "
                 "are centred at their position with the axis along x (cone base at -height/2), boxes have length along x, "
                 "width along y and height along z; rotations yaw (z), pitch (y), roll (x). Check the model in the DRAMA GUI "
                 "before important runs."))
    files = gui_drama.model_files(INPUT)
    if not files:
        st.error(T("No objects.xml found in input_data"))
        return
    label = st.selectbox(T("Model"), list(files), format_func=lambda l: l if not l.startswith("scenarios/")
                         else l + T(" (written by PyDrama, overwritten by the next run of this scenario)"))
    path = files[label]
    mtime = os.path.getmtime(path)
    key = f"{label}@{mtime}"
    tree, objects, connections = gui_drama.read_model(path)
    st.caption(os.path.relpath(path, ROOT))

    st.markdown(f"**{T('Components')}**")
    shapes = list(gui_drama.SHAPES)
    edited = st.data_editor(
        objects, key=f"obj_{key}", num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "name": st.column_config.TextColumn(T("name"), help=T("REAT reads the material behind ' - ' (e.g. 'Tank - AA2219')")),
            "shape": st.column_config.SelectboxColumn(T("shape"), options=shapes),
            "radius": st.column_config.NumberColumn("radius [m]", format="%.4g"),
            "innerRadius": st.column_config.NumberColumn("innerRadius [m]", format="%.4g"),
            "height": st.column_config.NumberColumn("height [m]", format="%.4g"),
            "length": st.column_config.NumberColumn("length [m]", format="%.4g"),
            "width": st.column_config.NumberColumn("width [m]", format="%.4g"),
            "mass": st.column_config.NumberColumn("mass [kg]", format="%.6g"),
            "material": st.column_config.TextColumn(T("DRAMA material")),
            "x": st.column_config.NumberColumn("x [m]", format="%.4g"),
            "y": st.column_config.NumberColumn("y [m]", format="%.4g"),
            "z": st.column_config.NumberColumn("z [m]", format="%.4g"),
            "yaw": st.column_config.NumberColumn("yaw [°]", format="%.4g"),
            "pitch": st.column_config.NumberColumn("pitch [°]", format="%.4g"),
            "roll": st.column_config.NumberColumn("roll [°]", format="%.4g"),
            "quantity": st.column_config.NumberColumn(T("quantity"), min_value=1, step=1),
            "temperature": st.column_config.NumberColumn("T₀ [K]", format="%.4g"),
            "color": st.column_config.TextColumn(T("colour"), help="#RRGGBB"),
            "uniqueID": st.column_config.TextColumn("uniqueID", disabled=True),
        })
    edited = edited.copy()
    edited["uniqueID"] = edited["uniqueID"].fillna("")
    for col, default in (("x", 0.0), ("y", 0.0), ("z", 0.0), ("yaw", 0.0), ("pitch", 0.0), ("roll", 0.0), ("quantity", 1),
                         ("drag", 1.0), ("lift", 1.0), ("sideForce", 1.0), ("averageHeatFlux", 1.0), ("temperature", 300.0)):
        edited[col] = edited[col].fillna(default)
    edited["shape"] = edited["shape"].fillna("cylinder")
    edited["color"] = edited["color"].fillna("#808080")

    c1, c2 = st.columns([3, 1])
    with c2:
        st.metric(T("Total mass"), f"{edited['mass'].fillna(0).mul(edited['quantity']).sum():,.1f} kg")
        st.metric(T("Components"), len(edited))
        highlight = st.selectbox(T("Highlight"), [None] + list(edited["name"].astype(str)),
                                 format_func=lambda v: T("all") if v is None else v)
        by_mat = edited.assign(m=edited["mass"].fillna(0) * edited["quantity"])
        by_mat["REAT material"] = by_mat["name"].astype(str).str.split(" - ").str[-1]
        st.dataframe(by_mat.groupby("REAT material")["m"].sum().rename("kg").round(1), width="stretch")
    with c1:
        show(model_figure(edited, highlight), key=f"fig_{key}")

    st.markdown(f"**{T('Connections and break-up altitude')}**")
    st.caption(T("Each connection holds two components together until the break-up altitude (or until one of them melts)."))
    names = list(edited["name"].astype(str))
    conns = st.data_editor(
        connections, key=f"con_{key}", num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "object_1": st.column_config.SelectboxColumn(T("component 1"), options=names),
            "object_2": st.column_config.SelectboxColumn(T("component 2"), options=names),
            "connectionArea": st.column_config.NumberColumn(T("connection area [m²]"), format="%.4g"),
            "breakUpAltitude": st.column_config.NumberColumn(T("break-up altitude [m]"), format="%.6g"),
            "uniqueID_1": None, "uniqueID_2": None,
        })
    st.caption(T("For F9 and GM1/GM2 models PyDrama sets all break-up altitudes from config.py "
                 "(fragmentation_altitude_f9, fragmentation_altitude); own models keep the values of this table."))

    problems = gui_drama.check_model(edited, conns)
    for p in problems:
        st.warning(p)
    st.markdown(f"**{T('Save')}**")
    c1, c2, c3 = st.columns(3)
    new_name = c1.text_input(T("Name of the own model"), value=re.sub(r"_(Tumbling|Fixed)$", "", label.split("/")[-1]) + "_own")
    attitude = c2.selectbox(T("Attitude in SARA"), ["_Tumbling", "_Fixed"],
                            format_func=lambda s: {"_Tumbling": T("tumbling"), "_Fixed": T("fixed")}[s])
    target = re.sub(r"[^A-Za-z0-9_.-]+", "_", new_name.strip()) + attitude
    c1.caption(T("Saved as input_data/{t}/; use it as generic_model = {t} in the scenario.", t=target))
    blocked = bool([p for p in problems if "REAT takes the material" not in p])
    if c3.button(T("Save as own model"), type="primary", disabled=blocked or not new_name.strip()):
        try:
            out = gui_drama.save_as_model(tree, edited, conns, path, INPUT, target)
            st.success(T("Saved: {p}", p=os.path.relpath(out, ROOT)))
        except Exception as e:
            st.error(str(e))
    with c3.expander(T("Overwrite this file")):
        st.caption(T("The current file is kept as objects.xml.bak_<time>. Built-in models (F9, GM1, GM2): the scaling of "
                     "GM1/GM2 uses the component names, so keep them."))
        if st.button(T("Overwrite objects.xml"), disabled=blocked):
            backup = gui_drama.write_model(tree, edited, conns, path)
            st.success(T("Saved; backup: {b}", b=os.path.relpath(backup, ROOT) if backup else "-"))
            st.rerun()
    st.download_button(T("Download edited objects.xml"), disabled=blocked,
                       data=(lambda: _tree_bytes(tree, edited, conns)) if not blocked else b"",
                       file_name="objects.xml", mime="application/xml")


def _tree_bytes(tree, objects, connections):
    buf = io.BytesIO()
    gui_drama.build_tree(tree, objects, connections).write(buf, encoding="utf-8", xml_declaration=True)
    return buf.getvalue()


# ---------------------------------------------------------------- result page
@st.cache_data
def load_csv(path, mtime):
    return pd.read_csv(path)


def species_of(frame):
    return [c for c in frame.columns if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(frame[c])]


def short_name(folder):
    m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})_(.*)", os.path.basename(folder))
    return f"{m.group(5)} ({m.group(1)} {m.group(2)}:{m.group(3)})" if m else os.path.basename(folder)


def coast_traces():
    k = ink()
    xs, ys = [], []
    for line in coastlines():
        arr = np.array(line)
        xs += list(arr[:, 0]) + [None]
        ys += list(arr[:, 1]) + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=k["coast"], width=0.8), hoverinfo="skip", showlegend=False)


def results_page():
    st.title(T("Results"))
    folders = run_folders()
    if not folders:
        st.info(T("No GUI runs yet (output_data/gui/)."))
        return
    default = st.session_state.get("result_folder")
    idx = folders.index(default) if default in folders else 0
    folder = st.selectbox(T("Run"), folders, index=idx, format_func=short_name)
    vars_ = variants(folder)
    runs = {}
    for label, sub in vars_.items():
        for (scen, method), path in emission_files(sub).items():
            runs[f"{method}{' | ' + label if label else ''}"] = path
    traj_path = trajectory_file(next(iter(vars_.values())))
    t1, t2, t3, t4 = st.tabs([T("Trajectory"), T("Emissions"), T("Altitude profile"), T("Log and files")])

    with t1:
        if traj_path is None:
            st.info(T("No trajectory file"))
        else:
            traj = load_csv(traj_path, os.path.getmtime(traj_path))
            obj_col = "ObjectName" if "ObjectName" in traj.columns else None
            alt = "Altitude [km]" if "Altitude [km]" in traj.columns else None
            groups = traj.groupby(obj_col) if obj_col else [(T("vehicle"), traj)]
            c1, c2 = st.columns(2)
            f1, f2, f3 = go.Figure(), go.Figure(), go.Figure()
            f3.add_trace(coast_traces())
            for i, (obj, g) in enumerate(groups):
                color = SERIES[i % len(SERIES)]
                if alt:
                    f1.add_trace(go.Scatter(x=g["Time [s]"], y=g[alt], mode="lines", name=str(obj), line=dict(color=color, width=1.6)))
                if "Mass [kg]" in g.columns:
                    f2.add_trace(go.Scatter(x=g["Time [s]"], y=g["Mass [kg]"], mode="lines", name=str(obj),
                                            line=dict(color=color, width=1.6), showlegend=False))
                if {"Lon [deg]", "Lat [deg]"} <= set(g.columns):
                    f3.add_trace(go.Scatter(x=g["Lon [deg]"], y=g["Lat [deg]"], mode="lines", name=str(obj),
                                            line=dict(color=color, width=1.6), showlegend=False))
            with c1:
                show(base_layout(f1, T("Time [s]"), T("Altitude [km]"), height=430), key="traj_alt")
            with c2:
                if f2.data:
                    show(base_layout(f2, T("Time [s]"), T("Mass [kg]"), height=430), key="traj_mass")
            lon = traj["Lon [deg]"] if "Lon [deg]" in traj.columns else pd.Series([0.0])
            lat = traj["Lat [deg]"] if "Lat [deg]" in traj.columns else pd.Series([0.0])
            pad = 5
            base_layout(f3, T("Longitude [°]"), T("Latitude [°]"), height=430)
            f3.update_xaxes(range=[lon.min() - pad, lon.max() + pad])
            f3.update_yaxes(range=[lat.min() - pad, lat.max() + pad], scaleanchor="x")
            show(f3, key="traj_map")
            if obj_col and "d_m [kg]" in traj.columns:
                summary = traj.groupby(obj_col).agg(**{T("initial mass [kg]"): ("Mass [kg]", "first"),
                                                      T("final mass [kg]"): ("Mass [kg]", "last"),
                                                      T("ablated [kg]"): ("d_m [kg]", "sum"),
                                                      T("lowest altitude [km]"): (alt, "min")})
                st.dataframe(summary.round(2), width="stretch")
                st.caption(T("Total ablated mass: {m:,.1f} kg", m=traj["d_m [kg]"].sum()))

    frames = {k: load_csv(p, os.path.getmtime(p)) for k, p in runs.items()}
    with t2:
        if not frames:
            st.info(T("No emission file in this run"))
        else:
            totals = pd.DataFrame({k: f[species_of(f)].sum() for k, f in frames.items()}).fillna(0.0)
            totals = totals.loc[totals.max(axis=1).sort_values(ascending=False).index]
            n = st.slider(T("Number of species"), 5, min(40, len(totals)), min(15, len(totals)))
            fig = go.Figure()
            for i, col in enumerate(totals.columns):
                fig.add_trace(go.Bar(x=totals.index[:n], y=totals[col].iloc[:n], name=col, marker_color=SERIES[i % len(SERIES)]))
            log = st.checkbox(T("Logarithmic axis"), value=True)
            base_layout(fig, T("Species"), T("Emitted mass [kg]"), height=460)
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.08))
            fig.update_xaxes(type="category")
            if log:
                fig.update_yaxes(type="log")
            show(fig, key="em_bar")
            info = pd.DataFrame({k: {T("ablated mass [kg]"): f["d_m [kg]"].sum() if "d_m [kg]" in f else np.nan,
                                     T("total emissions [kg]"): f[species_of(f)].sum().sum()} for k, f in frames.items()})
            st.dataframe(info.round(2), width="stretch")
            st.dataframe(totals.round(6), width="stretch", height=300)
            st.download_button(T("Totals as CSV"), totals.to_csv().encode("utf-8"), file_name="REAT_totals.csv", mime="text/csv")

    with t3:
        if frames:
            all_species = list(totals.index)
            chosen = st.multiselect(T("Species"), all_species, default=all_species[:5])
            dh = st.number_input(T("Altitude bin [km]"), value=2.0, min_value=0.5, step=0.5)
            fig = go.Figure()
            for i, sp in enumerate(chosen):
                for j, (k, f) in enumerate(frames.items()):
                    if sp not in f.columns or "Altitude [km]" not in f.columns:
                        continue
                    bins = (f["Altitude [km]"] // dh) * dh + dh / 2
                    prof = f.groupby(bins)[sp].sum() / dh
                    prof = prof[prof > 0]
                    fig.add_trace(go.Scatter(x=prof.values, y=prof.index, mode="lines+markers", name=f"{sp} | {k}",
                                             line=dict(color=SERIES[i % len(SERIES)], dash=DASHES[j % len(DASHES)], width=1.8),
                                             marker=dict(size=4)))
            show(base_layout(fig, T("Emission [kg/km]"), T("Altitude [km]"), height=560, xlog=True), key="em_prof")

    with t4:
        for label, sub in vars_.items():
            log_path = os.path.join(sub, "run.log")
            if os.path.exists(log_path):
                with st.expander(T("Log") + (f" {label}" if label else "")):
                    with open(log_path, encoding="utf-8", errors="replace") as f:
                        st.code(f.read()[-20000:], language=None)
            settings = os.path.join(sub, "run_settings.json")
            if os.path.exists(settings):
                with st.expander(T("Settings") + (f" {label}" if label else "")):
                    with open(settings, encoding="utf-8") as f:
                        st.json(json.load(f))
        st.download_button(T("Run folder as ZIP"), data=lambda: folder_zip(folder),
                           file_name=os.path.basename(folder) + ".zip", mime="application/zip")


# ---------------------------------------------------------------- main
PAGES = ["Input", "DRAMA model", "Results"]
if "goto" in st.session_state:
    st.session_state["page"] = st.session_state.pop("goto")
elif "page" not in st.session_state and st.query_params.get("page") in PAGES:
    st.session_state["page"] = st.query_params["page"]
if "lang" not in st.session_state and st.query_params.get("lang") in ("en", "de"):
    st.session_state["lang"] = "Deutsch" if st.query_params["lang"] == "de" else "English"
st.sidebar.radio("Language / Sprache", ["English", "Deutsch"], key="lang", horizontal=True)
page = st.sidebar.radio(T("Window"), PAGES, key="page", format_func=T)
st.sidebar.markdown("---")
st.sidebar.caption(T("REAT V1.1.0, GUI beta test. Runs are stored in output_data/gui/."))
if page == "Input":
    input_page()
elif page == "DRAMA model":
    model_page()
else:
    results_page()

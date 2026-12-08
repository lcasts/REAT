"""Runs one REAT calculation for the GUI (gui.py) in its own process.

Usage: python scripts/gui_runner.py <run_folder>

<run_folder>/run_settings.json holds the config values set in the GUI. The
scenario is read from <run_folder>/scenarios.xlsx and the trajectory and
emission results are written into <run_folder>. Values that the GUI does not
set keep the value of input_data/config.py. An own trajectory
(<run_folder>/user_trajectory.csv) is used for traj_inp_data = 'OwnBallistic'.
PyDrama writes its SARA project as usual into input_data/scenarios/<scenario>/.
"""
import json
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(run_folder):
    run_folder = os.path.abspath(run_folder)
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)

    with open(os.path.join(run_folder, "run_settings.json"), encoding="utf-8") as f:
        settings = json.load(f)

    from scripts import config_compat  # noqa: F401  (also applies the defaults)
    from input_data import config

    for name, value in settings.get("config", {}).items():
        setattr(config, name, value)

    out = {
        "output_data_folder_path_trajectory": "trajectory",
        "output_data_folder_path_nasa_cea": "emissions",
        "output_data_folder_path_excel": os.path.join("data_raw", "excel"),
        "output_data_folder_path_raw": os.path.join("data_raw", "txt"),
    }
    for name, sub in out.items():
        path = os.path.join(run_folder, sub)
        os.makedirs(path, exist_ok=True)
        setattr(config, name, path + os.sep)
    config.file_name_scenarios = os.path.join(run_folder, "scenarios.xlsx")
    config.all_scenarios = True
    config.user_defined_scenarios = []

    user_trajectory = os.path.join(run_folder, "user_trajectory.csv")
    if settings.get("use_user_trajectory") and os.path.exists(user_trajectory):
        config.file_name_ext_trajectory = user_trajectory

    runpy.run_path(os.path.join(ROOT, "main.py"), run_name="__main__")
    print("REAT GUI run finished.")


if __name__ == "__main__":
    main(sys.argv[1])

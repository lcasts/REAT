# **REAT**

### _Re-entry Emission Assessment Tool_

REAT is a Python-based tool licensed under the GNU Affero General Public License v3.0. The licence can be found in LICENSE. For licensing outside the AGPL v3.0 (e.g. use in closed-source or commercial software), please contact jan-steffen.fischer[at]ecodeltav.com. It is designed to calculate the global emissions of specified re-entering space transportation vehicles. By combining trajectory simulation, atmospheric modeling, emission inventories, and optional integrating NASA's Chemical Equilibrium Analysis (CEA), it provides detailed insights into re-entry vehicle emissions. The program is highly customizable and supports both simplified and advanced emission calculations. It should be noted that the re-entry and emission calculation is currently subject to great uncertainties and therefore the results should be considered with caution.
REAT is a scientific project and if you use it for publications or presentations in science, please support the project by citing the tool as following:
Jan-Steffen Fischer and Sebastian Winterhoff and Felix Dorn and Stefanos Fasoulas, Re-entry Emission Assessment Tool (REAT), Version 1.1.0. University of Stuttgart. 2026. Available: https://github.com/lcasts/REAT

---

## **Features**

- **Trajectory simulation**: Calculates detailed re-entry trajectories for each space transportation vehicle (either (semi-)ballistic for heat protected objects or with pydrama for destructive re-entries.)
- **Atmospheric modeling**: Integrates environmental data from pymsis module based on NRLMSIS from Emmert et al. 2021 for accurate analysis.
- **Emission analysis**: Computes emissions either using Emission Indices or NASA CEA or Cantera.
- **Customizable scenarios**: Easily specify re-entries, stages, and analysis parameters.
- **DRAMA models**: Generic models (F9, GM1, GM2) scaled to the scenario or own models used unscaled with their own break-up altitudes.
- **Emission indices from the READ inventory**: Emission index method `REAT` with mean emission indices per material and 5 km altitude band.
- **Graphical user interface (beta)**: Browser GUI for single runs, x_ab studies, result plots and editing of DRAMA models.

---

## **How to Use**

### 1. **Include NASA CEA Software & Prepare Input Data**

- Include NASA CEA Software:

  - Since V1.1.0 REAT uses the open-source NASA CEA v3.3.4 (`https://github.com/nasa/cea`, Apache License 2.0) by default (`cea_backend = "open"` in `config.py`). The unmodified Windows x64 build is shipped in `NASA_CEA/open/` together with its licence and notice files. On Linux and macOS run `python scripts/get_cea.py` once; it downloads the build of the same release for your platform into `NASA_CEA/open/` and checks the SHA-256 checksums.
  - The former closed FCEA2 can still be used with `cea_backend = "fcea2"`: put `FCEA2.exe`, `thermo.lib` and `trans.lib` into `/NASA_CEA` (available on request at `https://software.nasa.gov/software/LEW-17687-1`).
  - REAT writes the same CEA input files for both backends; `scripts/cea_interface.py` adapts them for v3 and reads its output into the same format. Example_Falcon_9_pyDRAMA (NASA CEA tp, NOx with the CEA shock problem): total emissions within 0.001 %, NO within 0.03 % of FCEA2; with `problem_hotgas_calculation = "hp"` within 0.003 % for the main species. Larger relative deviations only occur for trace species below 0.02 kg in total (Cl and Fe compounds), because FCEA2 prints mass fractions with 5 digits and v3 with full precision. v3 writes no `.plt` files.
  - You can still calculate the trajectory and use emission indices without NASA CEA.

- Update all required data files in the `input_data` folder:

  - All Excel Files include an extra README sheet for further informations.
  - `config.py`: Core configuration file to customize analysis.
  - `emission_indices.xlsx` Definition of the emission indices for simplified calculation for a specific method and altitude (called `emission_factors.xlsx` before V1.1.0; old file, sheet and config names still work with a warning).
  - `material_data.xlsx` Definition of the structural materials and their composition for emission calculation.
  - `scenarios.xlsx` Definition of the re-entry initial state and vehicle parameters (optional columns `A_ref` and `A_ref_axial` for the broadside and nose-on reference areas of ballistic entries).
  - `aero_data.xlsx` Angle-of-attack schedule and C_D/L/D tables for ballistic entries.
  - `example_trajectory_ballistic.csv` Example file which contains the definition of the trajectory for own inputs (OwnBallistic)

### 2. **Customize Configurations**

- Modify the `config.py` file to define your analysis:
  - **Scenarios**: Specify scenarios to process (`user_defined_scenarios` or all scenarios).
  - **Simulation**: Adjust numerical methods, tolerances, and simulation duration.
  - **Emission settings**: Choose between simplified emission indices or NASA CEA or Cantera (preliminary) for structural emission calculations and NASA CEA or Cantera for NOx emission calculation.
  - **Data compression**: Optimize runtime by compressing atmospheric data for ballistic trajectory calculation.
  - **Scenario file**: `file_name_scenarios` can also be set with the environment variable `REAT_SCENARIO_FILE`.

### 3. **Run the Program**

1. **Set Up the Virtual Environment** (tested with Python 3.13)

   - Create a virtual environment (if not already created):
     ```bash
     python -m venv .venv
     ```
   - Activate the virtual environment:
     - On Windows:
       ```bash
       .venv\Scripts\activate
       ```
     - On macOS/Linux:
       ```bash
       source .venv/bin/activate
       ```

2. **Install Required Python Modules**

   - Install the dependencies listed in `requirements.txt`:
     ```bash
     pip install -r requirements.txt
     ```

3. **Install DRAMA Python Module**

   - Install DRAMA python module from an existing DRAMA installation. DRAMA is available under https://sdup.esoc.esa.int/drama/ for download. REAT supports DRAMA 4.x (tested with 4.1.0 and 4.1.4) and DRAMA 3.x (tested with 3.1.1).
   - Install the python DRAMA module:
     ```bash
     pip install "<DRAMA installation directory>/TOOLS/drama_python_package"   # DRAMA 4.x
     pip install "<DRAMA installation directory>/TOOLS/python_package"         # DRAMA 3.x
     ```
   - If the DRAMA installation directory is write-protected (e.g. `C:\Program Files`), pip cannot build the package there; copy the folder `drama_python_package` to a writable place and install it from the copy.
   - DRAMA 4 (SARA with SESAM 2.2) writes additional columns into the trajectory and aerothermal files (`DynPressure [Pa]`, `Load Factor [g]`, `Rad Cooling [W]`). REAT reads the column names from the file header, so results of both versions (PyDrama and OwnDrama) can be read. For Example_Falcon_9_pyDRAMA DRAMA 4.1.0 gives 1.4 % less ablated mass than DRAMA 3.1.1 (total emissions with NASA CEA +3.2 %); these are differences of the DRAMA versions.

4. **Execute the Main Script**

   - Run the program:
     ```bash
     python main.py
     ```

5. **View the Results**
   - Results will be saved in the `output_data` folder:
     - **`data_raw/`**: Contains the raw data files.
     - **`emissions/`**: Contains emissions data for all timesteps as CSV files. With `all_scenarios = False` the file names get the suffix `_xab_<x_ab>` (e.g. `_xab_1_2`).
     - **`trajectory/`**: Contains the trajectory data for all timesteps as CSV files.

### 4. **Use Cases**

`scenarios.xlsx` also holds the use cases of the dissertation (rows starting with `UC_`). Run one by setting `all_scenarios = False`, `user_defined_scenarios = ["<scenario>"]` and the config switches below in `config.py`, then `python main.py`.

| Use case | Scenario | Files | Config switches |
|---|---|---|---|
| Falcon 9-435 upper stage, inventory initial state | `UC_Falcon_9-435_Inventory_pyDRAMA` | DRAMA model `F9_Tumbling` | `traj_inp_data = 'PyDrama'`, `fragmentation_altitude_f9 = 80000` |
| Falcon 9-435 upper stage, optical break-up | `UC_Falcon_9-435_Optical_pyDRAMA` | DRAMA model `F9_Tumbling` | `traj_inp_data = 'PyDrama'`, `fragmentation_altitude_f9 = 83100` |
| Falcon 9-435 upper stage, trajectory fit | `UC_Falcon_9-435_Fit_pyDRAMA` | DRAMA model `F9_Tumbling` | `traj_inp_data = 'PyDrama'`, `fragmentation_altitude_f9 = 83468.7190557269` |
| Starship IFT-13 ship, ballistic | `UC_Starship_IFT-13_Ballistic` | `aero_data.xlsx` | `traj_inp_data = 'Ballistic'` (default aero settings) |
| Starship IFT-13 ship, reconstructed trajectory | `UC_Starship_IFT-13_OwnBallistic` | `Starship_IFT_13_trajectory_reconstructed.csv` | `traj_inp_data = 'OwnBallistic'`, `file_name_ext_trajectory = 'input_data/Starship_IFT_13_trajectory_reconstructed.csv'` |

The dissertation varies `x_ab` from 1.1 to 16; the default is 4.

### 5. **Graphical User Interface (optional, beta)**

A browser GUI (Streamlit) for single runs, x_ab studies, result plots and the DRAMA models. `main.py` and `config.py` work as before; the GUI does not change `config.py`.

1. Install the GUI modules (in addition to `requirements.txt` and DRAMA):
   ```bash
   pip install -r requirements_gui.txt
   ```
2. Start the GUI in the REAT folder:
   ```bash
   streamlit run gui.py
   ```
   The GUI opens in the browser (http://localhost:8501). Language: English or German (sidebar).

- **Input**: scenario (row of `scenarios.xlsx` or own values), trajectory method (PyDrama, OwnDrama, OwnScarab, OwnDebrisk, Ballistic, OwnBallistic with upload of a trajectory CSV), emission method (emission indices or NASA CEA, x_ab, temperature factor, wake run) and run. Several x_ab values start an x_ab study. A run can be cancelled.
- **DRAMA model**: 3D view of `objects.xml` (cylinders, cones, rings and boxes with their position and rotation), editable tables of the objects and connections (mass, dimensions, material, break-up altitude), total mass and mass per REAT material. Changes are saved as an own model `input_data/<name>_Tumbling` or `_Fixed` (the suffix sets the attitude) or overwrite the model with a backup `objects.xml.bak_<time>`. Own models can be used with PyDrama; they are not scaled and keep their own break-up altitudes.
- **Results**: trajectory (altitude, mass, ground track), emissions per species and material, altitude profile, log, settings and download of all files as ZIP.

Each GUI run is stored in `output_data/gui/<date>_<scenario>/` with `run_settings.json`, the scenario file, the log and the output folders. The coastlines of the ground track are from Natural Earth (public domain).

<img src="docs/images/gui_input.png" width="750" alt="REAT GUI: input">

<img src="docs/images/gui_drama.png" width="750" alt="REAT GUI: DRAMA model">

<img src="docs/images/gui_trajectory.png" width="750" alt="REAT GUI: results, trajectory">

<img src="docs/images/gui_emissions.png" width="750" alt="REAT GUI: results, emissions">

### 6. **Optional Utilities**

- To clean up the output folder:
  ```bash
  python cleanup_output_data.py
  ```
  It also removes the PyDrama run folders in `input_data/scenarios/` and an `objects.xml` that the DRAMA package may leave in the REAT folder; the `.gitkeep` placeholders are kept.

---

## **Folder Structure**

```
.
├── input_data/                 # Contains all input files
│   ├── config.py
│   ├── cea_species.yaml        # Contains the converted thermo.lib database
│   ├── F9_Tumbling/, GM1_Tumbling/, GM2_Tumbling/   # Generic DRAMA models (own models: <name>_Tumbling or <name>_Fixed)
│   ├── drama_model_folder\SARA\REENTRY\input
│   │   ├── materials.xml       # Contains material data
│   │   └── objects.xml         # Contains DRAMA model description
│   ├── emission_indices.xlsx
│   ├── material_data.xlsx
│   ├── scenarios.xlsx
│   ├── aero_data.xlsx
│   ├── folder_to_SCARAB_or_DEBRISK_output # Optional
│   ├── example_trajectory_ballistic.csv  # Optional
│   ├── scenarios/              # PyDrama model and result folder per scenario (created by the run)
│   └── Starship_IFT_13_trajectory_reconstructed.csv  # Use case
├── NASA_CEA/                   # FCEA2 files (optional, cea_backend = "fcea2")
│   └── open/                   # Open-source NASA CEA v3.3.4 (Windows build, LICENSE.txt, NOTICE.txt)
├── output_data/                # Folder for storing output results
│   ├── data_raw/               # Raw output files
│   ├── emissions/              # Emission results
│   ├── trajectory/             # Trajectory and atmospheric data
│   ├── gui/                    # GUI runs
├── scripts/                    # Helper scripts
│   ├── cea_interface.py        # Runs NASA CEA (open-source v3.3.4 or FCEA2) and reads its output
│   ├── config_compat.py        # Old config names and defaults for options added in V1.1.0
│   ├── data_processing.py
│   ├── emissions.py
│   ├── get_cea.py              # Downloads NASA CEA v3.3.4 for Linux and macOS
│   ├── gui_drama.py            # GUI: read, check and write DRAMA objects.xml
│   ├── gui_i18n.py             # GUI: German texts
│   ├── gui_runner.py           # GUI: runs main.py with the settings of a GUI run
│   ├── gui_data/               # GUI: coastlines (Natural Earth)
│   └── trajectory.py
├── docs/images/                # Screenshots of the GUI for this README
├── changelog.txt               # Version history
├── .gitignore
├── gui.py                      # Graphical user interface (Streamlit, beta)
├── cleanup_output_data.py      # Script to clear output data
├── LICENSE                     # Software License Agreement
├── main.py                     # Main entry point for the tool
├── README.md                   # Main README
├── requirements.txt            # Required Python Modules
└── requirements_gui.txt        # Additional modules for the GUI
```

---

## **Technical Notes**

1. **Trajectory Calculation**:

   - There are multiple options for the trajectories:
      - OwnBallistic: Trajectory calculation using an existing ballistic trajectory file.
         - Using an existing ballistic trajectory file. An example is included in the input_data folder.
      - Ballistic: Trajectory calculation of (semi-)ballistic entry trajectories.
      - PyDrama: Trajectory calculation using the python package of DRAMA.
         - Using an existing DRAMA model with the materials.xml and objects.xml
         - Using a generic model to change mass and dimensions within the scenarios.xlsx file
         - Please make sure to use own materials for emission calculation to indicate the name of the material in the name of the systems each with their material seperated with "_-_" (e.g. RP1_Tank_-_AA2198) 
         - Alternatively the material can be extracted from DRAMA or DEBRISK Inputs. Please match them in the config to a material from the material_data.xlsx 
         - Each scenario gets its own model and result folder `input_data/scenarios/<scenario>`, so several scenarios can use the same vehicle.
         - `heat_flux_scaling` scales the DRAMA heat flux, `reflectivity_coefficient` sets the SARA reflectivity coefficient and `drama_materials = "input_data"` uses an own `input_data/materials.xml` instead of the one of the DRAMA installation.
      - OwnDrama: Trajectory calculation based on existing DRAMA files. Please make sure the folder is named as the vehicle.
         - Please make sure to name the systems each with their material seperated with "_-_" (e.g. RP1_Tank_-_AA2198)
      - OwnScarab: Trajectory calculation based on existing SCARAB files in `scarab_output_folder_path` (relative to the project folder). Please make sure the folder is named as the vehicle and includes all the fragment folders (1.1, 1.2, 2.1, ...) and output files.
         - The projected area is read from column 2 of `arshad.hst`.
         - Break-up continuations of the main body (0.1 -> 1.1 -> 2.1 ...) are merged into one object (column `ObjectID`), with a check that no ablated mass is lost.
      - OwnDebrisk: Trajectory calculation based on existing DEBRISK files. Please make sure the folder is named as the vehicle and includes the .dat output file.

2. **Emission Calculation**:
   - For PyDrama, OwnDrama, OwnScarab and OwnDebrisk runs
      - Emission calculation with either emission indices or NASA CEA TP (if added, can also be changed to HP), defined with either "use_emission_indices" or "use_nasa_cea" set as true.
      - `emission_index_method` selects the rows of `emission_indices.xlsx`: `"elemental"`, `"stoichiometric"` or `"REAT"`. The `"REAT"` rows are mean emission indices of the material combustion (NASA CEA, all x_ab from 1.1 to 16, `roberts_lam`) of the READ v1.0.1 re-entry inventory (doi:10.5281/zenodo.24190512; 1158 re-entries) per material and 5 km altitude band. Only time steps with one ablating material are used (42 % of the ablated mass); air species (N, O, NO, ...) are not included, they come from the air NOx calculation (`calculate_nox`). Bands with fewer than 3 re-entries are filled from the nearest band (see column `notes`). Available for A316L, AA2195, AA2198, AA2219, AA7075, CFRP_AA7075, Elec, Inconel718_Cu and LVA.
      - The combustion temperature follows from `temp_factor` (default `roberts_lam`) and the interaction area from `x_ab` (default 4). With HP the column "Temp ab [K]" holds the CEA combustion temperature.
      - Optional wake run (`material_wake_temperature`): the combustion products are brought to a lower temperature in a second CEA TP run, optionally mixed with hot gas (`hotgas_wake`, `wake_rof`). It replaces the former quench run.
   - For OwnBallistic and Ballistic trajectories:
      - NOx Emission calculation with either Cantera HP or NASA CEA Shock or HP (if added), defined with the "nox_method" variable.

## **Acknowledgments**
- The ballistic trajectory calculation code is partly based on a lecture from Adam Pagan and Georg Herdrich

- The authors would like to gratefully acknowledge funding by the German Space Agency DLR, funding reference 50RL2180 from the Federal Ministry for Economic Affairs and Climate Action of Germany based on a decision of the German Bundestag.

---

## **Contact**
- If you have questions, remarks or wishes please contact us under jan-steffen.fischer[at]ecodeltav.com
- For licensing outside the GNU Affero General Public License v3.0 (e.g. use in closed-source or commercial software), please contact the same address.

---

## Contributors
- **Jan-Steffen Fischer** - [lcasts](https://github.com/lcasts)
- **Sebastian Winterhoff** - [SWinterhoff](https://github.com/SWinterhoff)
- **Felix Dorn**
- **Tinus Breitinger**
- **Stefanos Fasoulas**

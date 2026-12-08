### This file includes all configs to execute main.py properly
### Structure: general settings first, then one region per trajectory input source,
### then emissions and paths. traj_inp_data selects which of the source regions applies.

#region: #### General Config ####
#### Imports ####
#-------------------------------------
import os
import numpy as np

#### Choose which Scenarios to process ####
#-------------------------------------
all_scenarios = True                        # When False only the user_defined_scenarios will be processed
user_defined_scenarios = ["Example_Falcon_9_pyDRAMA"]  # Based on the scenario name

#### Selection of Trajectory Data ####
#-------------------------------------
traj_inp_data = 'PyDrama'                # OwnBallistic, Ballistic, OwnDrama, PyDrama, OwnScarab, OwnDebrisk

#### Component Materials ####
#-------------------------------------
material_source = 'name'                    # 'name': from the component name behind '_-_'; 'model': from the simulation file (DRAMA/DEBRISK only)

#### Constants and Variables ####
#-------------------------------------
R = 287.058                 # J/(kg·K)      for p = ρ⋅R⋅T
kappa = 1.4                 # Heat capacity
delta_t = 1.0               # Timestep [s], trajectory integration and emission mass flow
avogadro_number = 6.02214076e23  # Molecules per mole

# Universal constants for the atmospheric state from the NRLMSIS composition
universal_gas_constant = 8.314462618   # J/(mol*K)
boltzmann_constant = 1.380649e-23      # J/K

# Monatomic species carry cv = 3/2 R, all others cv = 5/2 R (vibration neglected)
monatomic_species = {"O", "He", "H", "Ar", "N"}
threshold = 1e-15           # Species below this mass fraction count as zero
molar_masses = {            # Molar masses of the atm species in kg/mol
    'N2': 28.0134e-3,  # kg/mol
    'O2': 31.9988e-3,  # kg/mol
    'O': 16.00e-3,     # kg/mol
    'He': 4.002602e-3, # kg/mol
    'H': 1.00784e-3,   # kg/mol
    'Ar': 39.948e-3,   # kg/mol
    'N': 14.0067e-3,   # kg/mol
    #'aox': 16.00e-3,   # Anomalous oxygen, assume same as O
    'NO': 30.0061e-3   # kg/mol
}
#endregion

#region: #### OwnBallistic / Ballistic Config ####
#### External Simulation Data ####
#-------------------------------------
file_name_ext_trajectory = 'input_data/example_trajectory_ballistic.csv'   # only for traj_inp_data = 'OwnBallistic': external trajectory CSV file

#### Ballistic Trajectory Simulation Parameters ####
#-------------------------------------
t_max = 1750                # Maximum simulation time [s], stops a runaway integration
h_max = 125000              # Upper altitude bound [m], the integration stops above it
#t_span = (0, t_max)        # unused
#numeric_method = 'RK45'    # unused, would need the integrator on scipy.solve_ivp
#max_step = 0.1             # unused, the step size is delta_t

#### Angle of Attack Dependent Aerodynamics ####
#-------------------------------------
aero_schedule_basis = 'altitude'  # None = constant c_b/ldr from the scenario; 'altitude' [km] or 'time' [s]
aero_interpolation = 'linear'   # 'linear' between the breakpoints, or 'step' to hold each value
# alpha schedule and C_D/L-D tables come from their own workbook, C_D is normalised with the scenario's A_ref
file_name_aero = 'aero_data.xlsx'        # Workbook with the angle of attack aerodynamics
sheet_name_aero_schedule = 'schedule'        # Columns: altitude_km (or time_s) and alpha_deg
sheet_name_aero_coefficients = 'coefficients'  # Columns: alpha_deg, c_d and ldr

#### Constants of the Ballistic Model ####
#-------------------------------------
R_0 = 6.378388e6            # Mean Earth Radius [m] (WGS84)
g_0 = 9.80665               # Mean Earth Gravity [m/s²]
rho_0 = 1.225               # kg/m^3
#p_0 = 1013.25              # unused
a_bal = 617                 # W/m³
b_bal = 1000                # m/s
c_bal = 0.0001705           # Ws^3 kg^(-0.5) m^(-1)
sigma_bal = 5.670374E-08    # W/(m^2 K^4)
#endregion

#region: #### OwnDrama / PyDrama Config ####
#### Break-up ####
#-------------------------------------
fragmentation_altitude = 80000          # [m] break-up altitude for GM1/GM2, written into <breakUpTriggers> of objects.xml
fragmentation_altitude_f9 = 78600       # 78600 [m] same for F9_Tumbling/F9_Fixed, from the observed Falcon 9-435 fragmentation

#### Aerothermodynamics ####
#-------------------------------------
heat_flux_scaling = 1.0                 # [-] PyDrama only: factor on the average heat flux of every object (1.0 = unchanged)
reflectivity_coefficient = 1.0          # [-] PyDrama only: SARA reflectivity coefficient for solar radiation pressure

#### Material Data of SARA ####
#-------------------------------------
drama_materials = "default"             # PyDrama only: default (materials.xml of the DRAMA installation), input_data (own copy input_data/materials.xml)

#### Material Names of the DRAMA Model ####
#-------------------------------------
drama_material_map = {          # <material> in objects.xml -> material_data.xlsx, only for material_source = 'model'
    'drama-AA7075'          : 'AA7075',
    'drama-A316'            : 'A316L',
    'drama-Carbon-Carbon'   : 'CCSiC',
    'drama-Copper'          : 'Cu',
    'drama-HC-CFRP-8ply'    : 'CFRP',
    'drama-Inconel718'      : 'Inconel718',
    'drama-TiAl6v4'         : 'Ti6Al4V',
}
#endregion

#region: #### OwnScarab / OwnDebrisk Config ####
#### Material Names of the DEBRISK Model ####
#-------------------------------------
debrisk_material_map = {        # 'Material' in <run>.csv -> material_data.xlsx, only for material_source = 'model'; None = no counterpart
    'Aluminium DEBRISK'     : 'AA7075',
    'Steel DEBRISK'         : 'A316L',
    'Titanium DEBRISK'      : 'Ti6Al4V',
    'Copper DEBRISK'        : 'Cu',
    'CFRP DEBRISK'          : 'CFRP',
    'Inconel DEBRISK'       : 'Inconel718',
    'SiC DEBRISK'           : 'CCSiC',
    'Beryllium DEBRISK'     : None,
    'Platinum DEBRISK'      : None,
    'Invar DEBRISK'         : None,
    'Zerodur DEBRISK'       : None,
}
# SCARAB reads its materials per fragment from material.lst (SCARAB_MATERIAL_NAME_MAP in scripts/data_processing.py)
#endregion

#region: #### Data Compression Config ####
#### Applies to OwnDrama, PyDrama, OwnScarab and OwnDebrisk ####
#-------------------------------------
compress_data = True                # For faster emission calculation time with NASA CEA
compress_method = "height"          # Choose between "time" or "height" as the compression interval
compress_interval = 1               # Choose interval steps in [s] or [km]
compress_atmosphere = "averages"    # Choose "averages" to average the atmosphere data of the interval
#compress_atmosphere = "latest"     # Or choose "latest" for just the value at the given time/height step
interval_tolerance = 1e-6           # Allow for floating-point precision issues
compress_lat = .5                   # Spatial bin width in latitude [deg]
compress_lon = .5                   # Spatial bin width in longitude [deg]
#endregion

#region: #### Emissions Config ####
#### General Emission Config ####
#-------------------------------------
calculate_emissions = True         # Include emission calculation in the trajectory run
use_emission_indices = True         # Tabulated indices from emission_indices.xlsx
emission_index_method = "elemental"  # "stoichiometric", "elemental" or "REAT" (READ inventory mean, 5 km bands)
use_nasa_cea = True                 # Material combustion via NASA CEA
use_cantera = False                 # Material combustion via Cantera instead of NASA CEA
calculate_nox = True                # Air shock NOx
nox_method = "nasa_cea"             # nasa_cea, cantera
calculate_black_carbon = False      # for now not implemented
x_ab = 4                            # Emission calculation diameter factor for interaction
temp_factor = "roberts_lam"         # roberts_lam, roberts_turb, eckert_lam, eckert_turb, mix_temperature, isentropic, e.g. 0.5
Pr_lam = 0.7                        # Prandtl laminar, for the recovery temperature
Pr_turb = 0.9                       # Prandtl turbulent, for the recovery temperature

#### NASA CEA Config ####
#-------------------------------------
cea_backend = "open"                    # open: open-source NASA CEA v3.3.4 in cea_open_folder_path (shipped for Windows); fcea2: FCEA2.exe in nasa_cea_folder_path
trace = "1.e-15"                        # CEA trace limit
problem_material_combustion = "tp"      # tp, hp
problem_hotgas_calculation = "shock"       # tp/hp: equilibrium at the perfect-gas post-shock state; shock: CEA does the jump itself
# Oxidiser temperature t_air: cea_stagnation (CEA post-shock state brought to rest) or perfect_gas_stagnation
hotgas_air_temperature = "cea_stagnation"

#### Wake Config ####
#### Only for NASA CEA, material combustion ####
#-------------------------------------
material_wake_temperature = None    # [K] tp run of the combustion products at this temperature feeds the balance; None = off, e.g. 1500.0
hotgas_wake = False                 # False: products only; True: products (fuel) mixed with hot gas (oxid) at o/f = wake_rof
wake_rof = 2                        # [-] hot gas per kg of combustion products in the wake run, only for hotgas_wake = True
material_wake_pressure = "p_2"      # pressure of the wake run: p_stag (as combustion), p_2 (static post-shock), p_atm (ambient)

#### Cantera Config ####
#-------------------------------------
ct_species_phase_name = 'nox_emission'          # Phase in cea_species.yaml for the air/NOx equilibrium
cantera_material_element_threshold_pct = 0.5    # Elements below this share [%] are dropped from the material

#### Shock Problem Config ####
#### Only for problem_hotgas_calculation = "shock" ####
#-------------------------------------
shock_flags = "inc eq"              # CEA sub-problems: inc/ref incident/reflected, eq/fr equilibrium/frozen
shock_state = "inc_eq"              # Station used for the balance: inc_eq, inc_fz, ref_eq, ref_fz
shock_ions = False                  # Include ionised species (e-, NO+, N+, O+, ...)
shock_debug = False                 # CEA flag 'deb': write every iteration to the .out file
shock_mach_min = 1.05               # Below this free-stream Mach number CEA computes no shock solution
# Free-stream input for the CEA shock problem: u1 (velocity, CEA derives the speed of sound) or mach1
shock_input = "u1"
#endregion

#region: #### Folder Path, Data Names & Co. ####
#### Folders ####
#-------------------------------------
input_data_folder_path = 'input_data/'
# SCARAB result folders, one per scenario named like 'reentry_vehicle', relative to the project folder
scarab_output_folder_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'SCARAB_path', '')
output_data_folder_path_trajectory = 'output_data/trajectory'
output_data_folder_path_nasa_cea = 'output_data/emissions'
output_data_folder_path_excel = 'output_data/data_raw/excel/'
output_data_folder_path_raw = 'output_data/data_raw/txt/'
nasa_cea_folder_path = r'NASA_CEA/'             # FCEA2.exe, thermo.lib, trans.lib for cea_backend = "fcea2"
cea_open_folder_path = r'NASA_CEA/open/'        # cea(.exe), thermo.lib, trans.lib for cea_backend = "open" (python scripts/get_cea.py)

#### Tags ####
#-------------------------------------
output_data_trajectory_name = "TRAJ_"
output_data_emissions_name = "EMIS_"
output_data_raw_name = "RAW_"
output_data_compression_name = "COMP_"

#### Filenames ####
#-------------------------------------
nasa_cea_exe = 'FCEA2.exe'
file_name_emission_indices = 'emission_indices.xlsx'
sheet_name_emission_indices = 'Emission_Indices'

file_name_scenarios = 'scenarios.xlsx'
file_name_scenarios = os.environ.get("REAT_SCENARIO_FILE", file_name_scenarios)  # optional override by environment variable
sheet_name_scenarios = 'scenarios'

file_name_material_data = 'material_data.xlsx'
sheet_name_material_data = 'Material_Data'

file_name_ct_species = 'cea_species.yaml'

#### Colors for Terminal Outputs ####
#-------------------------------------
class colors:
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    DARKCYAN = '\033[36m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'
#endregion

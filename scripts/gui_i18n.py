"""German texts of the REAT GUI (gui.py). Key: English text as written in gui.py; value: German text with the
same {placeholders}. Texts missing here are shown in English."""

DE = {
    # Sidebar and pages
    "Window": "Fenster",
    "Input": "Eingabe",
    "DRAMA model": "DRAMA-Modell",
    "Results": "Ergebnisse",
    "REAT V1.1.0, GUI beta test. Runs are stored in output_data/gui/.":
        "REAT V1.1.0, GUI-Betatest. Die Läufe liegen in output_data/gui/.",
    "Beta test: the GUI is new in REAT V1.1.0 and still in testing. The results come from the same REAT code as python main.py; please check important results against a main.py run.":
        "Betatest: Die GUI ist neu in REAT V1.1.0 und noch in der Erprobung. Die Ergebnisse stammen aus demselben "
        "REAT-Code wie python main.py; wichtige Ergebnisse bitte mit einem main.py-Lauf prüfen.",
    "REAT: Re-entry Emission Assessment Tool": "REAT: Re-entry Emission Assessment Tool",
    "Choose a re-entry, the trajectory and emission settings and start the run. Values not shown here keep their value from input_data/config.py.":
        "Wiedereintritt wählen, Trajektorien- und Emissionseinstellungen festlegen und den Lauf starten. Nicht "
        "angezeigte Werte behalten ihren Wert aus input_data/config.py.",
    "1 Scenario": "1 Szenario",
    "2 Trajectory": "2 Trajektorie",
    "3 Emissions": "3 Emissionen",
    "4 Run": "4 Start",

    # Scenario
    "Scenario file (input_data)": "Szenariodatei (input_data)",
    "Template scenario": "Vorlage-Szenario",
    "The values of the template can be changed for this run; the scenario file itself is not changed.":
        "Die Werte der Vorlage können für diesen Lauf geändert werden; die Szenariodatei selbst bleibt unverändert.",
    "Scenario name of the run": "Szenarioname des Laufs",
    "value": "Wert",
    "Note of the template: {n}": "Notiz der Vorlage: {n}",

    # Trajectory
    "Trajectory input": "Trajektorie",
    "DRAMA/SARA run of a DRAMA model (generic or own model)": "DRAMA/SARA-Lauf eines DRAMA-Modells (generisches oder eigenes Modell)",
    "existing DRAMA/SARA results (folder named like the vehicle)": "vorhandene DRAMA/SARA-Ergebnisse (Ordner mit dem Namen des Fahrzeugs)",
    "ballistic trajectory of an intact vehicle (NOx only)": "ballistische Trajektorie eines intakten Fahrzeugs (nur NOx)",
    "own trajectory file of an intact vehicle (NOx only)": "eigene Trajektoriendatei eines intakten Fahrzeugs (nur NOx)",
    "existing SCARAB results": "vorhandene SCARAB-Ergebnisse",
    "existing DEBRISK results": "vorhandene DEBRISK-Ergebnisse",
    "**DRAMA model** (column generic_model of the scenario): {m}": "**DRAMA-Modell** (Spalte generic_model des Szenarios): {m}",
    "none": "keine",
    "Model {m} not found in input_data. Available: {a}": "Modell {m} nicht in input_data gefunden. Vorhanden: {a}",
    "Change the model in the scenario table (tab 1) or edit/create models in the window 'DRAMA model'. GM1/GM2 models are scaled to mass and size of the scenario; F9 and own models are used as they are.":
        "Das Modell in der Szenariotabelle (Reiter 1) ändern oder Modelle im Fenster „DRAMA-Modell“ bearbeiten/anlegen. "
        "GM1/GM2 werden auf Masse und Größe des Szenarios skaliert; F9 und eigene Modelle werden unverändert verwendet.",
    "Break-up altitude GM1/GM2 [m]": "Aufbruchhöhe GM1/GM2 [m]",
    "Break-up altitude F9 [m]": "Aufbruchhöhe F9 [m]",
    "Heat flux scaling [-]": "Skalierung des Wärmestroms [-]",
    "Reflectivity coefficient [-]": "Reflexionskoeffizient [-]",
    "SARA material data": "Materialdaten für SARA",
    "materials.xml of the DRAMA installation": "materials.xml der DRAMA-Installation",
    "The DRAMA python package is not installed (see README, DRAMA 4.x or 3.x).":
        "Das DRAMA-Python-Paket ist nicht installiert (siehe README, DRAMA 4.x oder 3.x).",
    "Time step [s]": "Zeitschritt [s]",
    "Maximum simulation time [s]": "Maximale Simulationszeit [s]",
    "Angle of attack schedule (aero_data.xlsx)": "Anstellwinkelverlauf (aero_data.xlsx)",
    "none (c_b, ldr of the scenario)": "keiner (c_b, ldr des Szenarios)",
    "CSV with the columns of input_data/example_trajectory_ballistic.csv: Time [s], date, Altitude [m], Altitude [km], Lat [deg], Lon [deg], Velocity [m/s], ReferenceArea [m^2].":
        "CSV mit den Spalten von input_data/example_trajectory_ballistic.csv: Time [s], date, Altitude [m], "
        "Altitude [km], Lat [deg], Lon [deg], Velocity [m/s], ReferenceArea [m^2].",
    "Own trajectory (CSV)": "Eigene Trajektorie (CSV)",
    "Uploaded file": "Hochgeladene Datei",
    "Example file {f}": "Beispieldatei {f}",
    "{m} reads existing results of the vehicle '{v}' (see README); the paths are set in config.py.":
        "{m} liest vorhandene Ergebnisse des Fahrzeugs „{v}“ (siehe README); die Pfade stehen in config.py.",
    "Material of the components": "Material der Komponenten",
    "from the name behind ' - '": "aus dem Namen hinter „ - “",
    "from the simulation model": "aus dem Simulationsmodell",
    "Compress the trajectory": "Trajektorie komprimieren",
    "Compression interval [km]": "Kompressionsintervall [km]",

    # Emissions
    "Calculate emissions": "Emissionen berechnen",
    "Ballistic and OwnBallistic: REAT computes the air NOx of the intact vehicle (method below).":
        "Ballistic und OwnBallistic: REAT berechnet das Luft-NOx des intakten Fahrzeugs (Methode unten).",
    "Emission indices": "Emissionsindizes",
    "emission indices": "Emissionsindizes",
    "Emission index method": "Methode der Emissionsindizes",
    "NASA CEA material combustion": "NASA CEA Materialverbrennung",
    "NASA CEA program": "NASA-CEA-Programm",
    "open-source NASA CEA v3.3.4": "Open-Source NASA CEA v3.3.4",
    "Cantera material combustion (preliminary)": "Cantera Materialverbrennung (vorläufig)",
    "Air NOx (shock)": "Luft-NOx (Stoß)",
    "NOx method": "NOx-Methode",
    "x_ab (several values: one run each)": "x_ab (mehrere Werte: je ein Lauf)",
    "x_ab: numbers separated by commas": "x_ab: Zahlen durch Kommas getrennt",
    "Combustion temperature": "Verbrennungstemperatur",
    "NASA CEA problems": "NASA-CEA-Probleme",
    "Material combustion": "Materialverbrennung",
    "Hot gas (air)": "Heißgas (Luft)",
    "Wake temperature [K] (empty: off)": "Nachlauftemperatur [K] (leer: aus)",
    "Wake temperature: number or empty": "Nachlauftemperatur: Zahl oder leer",

    # Run
    "Scenario": "Szenario",
    "Trajectory": "Trajektorie",
    "Emissions": "Emissionen",
    "air NOx ({m})": "Luft-NOx ({m})",
    "**Runs:** {n} (x_ab = {v}), compared in the result window": "**Läufe:** {n} (x_ab = {v}), Vergleich im Ergebnisfenster",
    "Scenario name: only letters, digits, '_', '-' and '.'": "Szenarioname: nur Buchstaben, Ziffern, „_“, „-“ und „.“",
    "date is no valid date (YYYY-MM-DDThh:mm:ss)": "date ist kein gültiges Datum (JJJJ-MM-TTThh:mm:ss)",
    "Missing or non-numeric scenario values: {m}": "Fehlende oder nicht numerische Szenariowerte: {m}",
    "generic_model {m} is no DRAMA model in input_data": "generic_model {m} ist kein DRAMA-Modell in input_data",
    "GM1/GM2 are scaled: scenario needs {m}": "GM1/GM2 werden skaliert: das Szenario braucht {m}",
    "DRAMA python package not installed": "DRAMA-Python-Paket nicht installiert",
    "Own trajectory: missing columns {m}": "Eigene Trajektorie: fehlende Spalten {m}",
    "NASA CEA ({b}) not found, see README": "NASA CEA ({b}) nicht gefunden, siehe README",
    "No emission method chosen: only the trajectory is calculated": "Keine Emissionsmethode gewählt: nur die Trajektorie wird berechnet",
    "NASA CEA and Cantera both on: two emission results": "NASA CEA und Cantera beide an: zwei Emissionsergebnisse",
    "Inputs complete": "Eingaben vollständig",
    "Estimated run time: about {d} (median of {n} earlier GUI runs with the same settings).":
        "Geschätzte Laufzeit: etwa {d} (Median von {n} früheren GUI-Läufen mit denselben Einstellungen).",
    "Run time estimate: no earlier GUI run with the same settings yet.":
        "Laufzeitschätzung: noch kein früherer GUI-Lauf mit denselben Einstellungen.",
    "Run cancelled; the run folder holds the results up to then.": "Lauf abgebrochen; der Laufordner enthält die Ergebnisse bis dahin.",
    "Run REAT": "REAT starten",
    "Run folder: {f}": "Laufordner: {f}",
    "Cancel run": "Lauf abbrechen",
    "REAT is running ...": "REAT läuft ...",
    "REAT is running: {lab} ({i}/{n}) ...": "REAT läuft: {lab} ({i}/{n}) ...",
    "REAT finished ({d})": "REAT fertig ({d})",
    "REAT stopped (exit code {c}) or wrote no emission file, see the log":
        "REAT abgebrochen (Exit-Code {c}) oder keine Emissionsdatei geschrieben, siehe Log",

    # DRAMA model
    "DRAMA model (objects.xml)": "DRAMA-Modell (objects.xml)",
    "View and edit the components of a DRAMA/SARA model. The 3D view is schematic: cylinders, cones and rings are centred at their position with the axis along x (cone base at -height/2), boxes have length along x, width along y and height along z; rotations yaw (z), pitch (y), roll (x). Check the model in the DRAMA GUI before important runs.":
        "Komponenten eines DRAMA/SARA-Modells ansehen und bearbeiten. Die 3D-Ansicht ist schematisch: Zylinder, Kegel "
        "und Ringe sitzen mittig auf ihrer Position mit der Achse entlang x (Kegelbasis bei -height/2), Quader haben "
        "length entlang x, width entlang y und height entlang z; Drehungen yaw (z), pitch (y), roll (x). Das Modell vor "
        "wichtigen Läufen in der DRAMA-GUI prüfen.",
    "No objects.xml found in input_data": "Keine objects.xml in input_data gefunden",
    "Model": "Modell",
    " (written by PyDrama, overwritten by the next run of this scenario)":
        " (von PyDrama geschrieben, beim nächsten Lauf dieses Szenarios überschrieben)",
    "Components": "Komponenten",
    "name": "Name",
    "REAT reads the material behind ' - ' (e.g. 'Tank - AA2219')": "REAT liest das Material hinter „ - “ (z. B. „Tank - AA2219“)",
    "shape": "Form",
    "DRAMA material": "DRAMA-Material",
    "quantity": "Anzahl",
    "colour": "Farbe",
    "Total mass": "Gesamtmasse",
    "Highlight": "Hervorheben",
    "all": "alle",
    "Connections and break-up altitude": "Verbindungen und Aufbruchhöhe",
    "Each connection holds two components together until the break-up altitude (or until one of them melts).":
        "Jede Verbindung hält zwei Komponenten bis zur Aufbruchhöhe zusammen (oder bis eine davon schmilzt).",
    "component 1": "Komponente 1",
    "component 2": "Komponente 2",
    "connection area [m²]": "Verbindungsfläche [m²]",
    "break-up altitude [m]": "Aufbruchhöhe [m]",
    "For F9 and GM1/GM2 models PyDrama sets all break-up altitudes from config.py (fragmentation_altitude_f9, fragmentation_altitude); own models keep the values of this table.":
        "Bei F9- und GM1/GM2-Modellen setzt PyDrama alle Aufbruchhöhen aus config.py (fragmentation_altitude_f9, "
        "fragmentation_altitude); eigene Modelle behalten die Werte dieser Tabelle.",
    "Save": "Speichern",
    "Name of the own model": "Name des eigenen Modells",
    "Attitude in SARA": "Lage in SARA",
    "tumbling": "taumelnd",
    "fixed": "fest",
    "Saved as input_data/{t}/; use it as generic_model = {t} in the scenario.":
        "Wird als input_data/{t}/ gespeichert; im Szenario als generic_model = {t} verwenden.",
    "Save as own model": "Als eigenes Modell speichern",
    "Saved: {p}": "Gespeichert: {p}",
    "Overwrite this file": "Diese Datei überschreiben",
    "The current file is kept as objects.xml.bak_<time>. Built-in models (F9, GM1, GM2): the scaling of GM1/GM2 uses the component names, so keep them.":
        "Die bisherige Datei bleibt als objects.xml.bak_<Zeit> erhalten. Mitgelieferte Modelle (F9, GM1, GM2): die "
        "Skalierung von GM1/GM2 nutzt die Komponentennamen, diese daher beibehalten.",
    "Overwrite objects.xml": "objects.xml überschreiben",
    "Saved; backup: {b}": "Gespeichert; Sicherung: {b}",
    "Download edited objects.xml": "Bearbeitete objects.xml herunterladen",

    # Results
    "No GUI runs yet (output_data/gui/).": "Noch keine GUI-Läufe (output_data/gui/).",
    "Run": "Lauf",
    "Altitude profile": "Höhenprofil",
    "Log and files": "Log und Dateien",
    "No trajectory file": "Keine Trajektoriendatei",
    "vehicle": "Fahrzeug",
    "Time [s]": "Zeit [s]",
    "Altitude [km]": "Höhe [km]",
    "Mass [kg]": "Masse [kg]",
    "Longitude [°]": "Längengrad [°]",
    "Latitude [°]": "Breitengrad [°]",
    "initial mass [kg]": "Anfangsmasse [kg]",
    "final mass [kg]": "Endmasse [kg]",
    "ablated [kg]": "abgetragen [kg]",
    "lowest altitude [km]": "niedrigste Höhe [km]",
    "Total ablated mass: {m:,.1f} kg": "Abgetragene Masse gesamt: {m:,.1f} kg",
    "No emission file in this run": "Keine Emissionsdatei in diesem Lauf",
    "Number of species": "Anzahl Spezies",
    "Logarithmic axis": "Logarithmische Achse",
    "Species": "Spezies",
    "Emitted mass [kg]": "Emittierte Masse [kg]",
    "ablated mass [kg]": "abgetragene Masse [kg]",
    "total emissions [kg]": "Emissionen gesamt [kg]",
    "Totals as CSV": "Summen als CSV",
    "Altitude bin [km]": "Höhenintervall [km]",
    "Emission [kg/km]": "Emission [kg/km]",
    "Log": "Log",
    "Settings": "Einstellungen",
    "Run folder as ZIP": "Laufordner als ZIP",
}

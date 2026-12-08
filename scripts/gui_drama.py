"""DRAMA/SARA model files (objects.xml) for the REAT GUI: reading into tables, writing back and 3D view.

objects.xml holds one <object> per component (primitive, mass, material, position, ...) and
<connection-to> elements (two uniqueIDs, connection area and break-up triggers). The GUI edits
the values in two tables; writing changes only the edited values and keeps all other elements
of the file (e.g. override shapes, tank or explosion settings) as they are.

Geometry of the 3D view (schematic, as in the models of REAT): cylinders, cones and rings are
centred at relativePosition with their axis along x, the cone base (radius) at -height/2 and its
tip at +height/2; boxes have length along x, width along y, height along z. Rotation
R = Rz(yaw) Ry(pitch) Rx(roll) (DRAMA: roll about x, pitch about y, yaw about z).
"""
import copy
import datetime as dt
import math
import os
import shutil
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

SHAPES = {                       # primitive -> dimensions in objects.xml
    "cylinder": ["radius", "height"],
    "cone": ["radius", "height"],
    "ring": ["radius", "length", "innerRadius"],
    "box": ["width", "height", "length"],
    "sphere": ["radius"],
}
DIMENSIONS = ["radius", "innerRadius", "height", "length", "width"]
OBJECT_COLUMNS = ["name", "shape", *DIMENSIONS, "mass", "material", "x", "y", "z", "yaw", "pitch", "roll",
                  "quantity", "temperature", "drag", "lift", "sideForce", "averageHeatFlux", "color", "uniqueID"]
CONNECTION_COLUMNS = ["object_1", "object_2", "connectionArea", "breakUpAltitude", "uniqueID_1", "uniqueID_2"]
POSITION = {"x": "cartX", "y": "cartY", "z": "cartZ", "yaw": "yaw", "pitch": "pitch", "roll": "roll"}
SCALING = ["drag", "lift", "sideForce", "averageHeatFlux"]


def model_files(input_folder):
    """{label: path} of the DRAMA models: input_data/<model>/SARA/REENTRY/input/objects.xml
    (generic and own models) and input_data/scenarios/<scenario>/... (written by PyDrama)."""
    out = {}
    for base, prefix in ((input_folder, ""), (os.path.join(input_folder, "scenarios"), "scenarios/")):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name, "SARA", "REENTRY", "input", "objects.xml")
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                out[prefix + name] = path
    return out


def _num(element, path, default=np.nan):
    text = element.findtext(path)
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _color(obj):
    c = obj.find("color")
    if c is None:
        return "#808080"
    rgb = [int(_num(c, k, 128)) for k in ("Red", "Green", "Blue")]
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def read_model(path):
    """(tree, objects table, connections table) of an objects.xml."""
    tree = ET.parse(path)
    root = tree.getroot()
    rows = []
    for obj in root.findall("object"):
        prim = obj.find("primitive")
        shape = prim[0].tag if prim is not None and len(prim) else ""
        row = {"name": obj.findtext("name", ""), "shape": shape}
        for dim in DIMENSIONS:
            row[dim] = _num(prim[0], dim) if shape else np.nan
        row["mass"] = _num(obj, "mass")
        row["material"] = obj.findtext("material", "")
        for col, tag in POSITION.items():
            row[col] = _num(obj, f"relativePosition/{tag}", 0.0)
        row["quantity"] = int(_num(obj, "quantity", 1))
        row["temperature"] = _num(obj, "temperature")
        for tag in SCALING:
            row[tag] = _num(obj, f"scalingFactors/{tag}", 1.0)
        row["color"] = _color(obj)
        row["uniqueID"] = obj.findtext("uniqueID", "")
        rows.append(row)
    objects = pd.DataFrame(rows, columns=OBJECT_COLUMNS)
    names = dict(zip(objects["uniqueID"], objects["name"]))
    conns = []
    for con in root.findall("connection-to"):
        ids = [e.text for e in con.findall("uniqueID")]
        ids += [""] * (2 - len(ids))
        conns.append({"object_1": names.get(ids[0], ids[0]), "object_2": names.get(ids[1], ids[1]),
                      "connectionArea": _num(con, "connectionArea", 0.0),
                      "breakUpAltitude": _num(con, "breakUpTriggers/altitude"),
                      "uniqueID_1": ids[0], "uniqueID_2": ids[1]})
    connections = pd.DataFrame(conns, columns=CONNECTION_COLUMNS)
    return tree, objects, connections


def check_model(objects, connections):
    """List of problems of the edited tables (empty if none)."""
    problems = []
    names = objects["name"].astype(str)
    if names.str.strip().eq("").any():
        problems.append("Every object needs a name.")
    dup = names[names.duplicated()].unique()
    if len(dup):
        problems.append("Object names must be unique: " + ", ".join(dup))
    for _, r in objects.iterrows():
        shape = r["shape"]
        if shape not in SHAPES:
            problems.append(f"{r['name']}: unknown shape {shape!r} (use {', '.join(SHAPES)}).")
            continue
        for dim in SHAPES[shape]:
            if not (pd.notna(r[dim]) and float(r[dim]) > 0):
                problems.append(f"{r['name']}: {dim} of the {shape} must be > 0.")
        if shape == "ring" and pd.notna(r["innerRadius"]) and pd.notna(r["radius"]) and r["innerRadius"] >= r["radius"]:
            problems.append(f"{r['name']}: innerRadius must be smaller than radius.")
        if not (pd.notna(r["mass"]) and float(r["mass"]) > 0):
            problems.append(f"{r['name']}: mass must be > 0.")
        if not str(r["material"]).strip():
            problems.append(f"{r['name']}: material is missing.")
        if " - " not in str(r["name"]):
            problems.append(f"{r['name']}: REAT takes the material from the name behind ' - ' "
                            f"(material_source = 'name'), e.g. 'Tank - AA2219'.")
    known = set(names)
    for _, c in connections.iterrows():
        for col in ("object_1", "object_2"):
            if str(c[col]) not in known:
                problems.append(f"Connection {c['object_1']} - {c['object_2']}: object {c[col]!r} does not exist.")
        if c["object_1"] == c["object_2"]:
            problems.append(f"Connection of {c['object_1']} with itself.")
    return problems


def _set(parent, tag, value):
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.text = value


def _fmt(value):
    value = float(value)
    return repr(int(value)) + ".0" if value.is_integer() else repr(value)


def _new_object(row):
    obj = ET.Element("object")
    for tag in ("name", "uniqueID", "primitive"):
        ET.SubElement(obj, tag)
    color = ET.SubElement(obj, "color")
    for k in ("Red", "Green", "Blue"):
        ET.SubElement(color, k).text = "128"
    for tag in ("mass", "material"):
        ET.SubElement(obj, tag)
    pos = ET.SubElement(obj, "relativePosition")
    for tag in POSITION.values():
        ET.SubElement(pos, tag).text = "0.0"
    ET.SubElement(obj, "quantity").text = "1"
    sf = ET.SubElement(obj, "scalingFactors")
    for tag in SCALING:
        ET.SubElement(sf, tag).text = "1.0"
    ET.SubElement(obj, "temperature").text = "300.0"
    return obj


def build_tree(tree, objects, connections):
    """New ElementTree from the original tree and the edited tables."""
    tree = copy.deepcopy(tree)
    root = tree.getroot()
    old = {o.findtext("uniqueID"): o for o in root.findall("object")}
    old_conns = root.findall("connection-to")
    for el in list(root):
        if el.tag in ("object", "connection-to"):
            root.remove(el)
    ids = {}
    for _, r in objects.iterrows():
        uid = str(r.get("uniqueID") or "").strip() or str(uuid.uuid4())
        obj = old.get(uid)
        obj = copy.deepcopy(obj) if obj is not None else _new_object(r)
        _set(obj, "name", str(r["name"]))
        _set(obj, "uniqueID", uid)
        prim = obj.find("primitive")
        if prim is None:
            prim = ET.SubElement(obj, "primitive")
        shape = str(r["shape"])
        if not len(prim) or prim[0].tag != shape:
            for child in list(prim):
                prim.remove(child)
            ET.SubElement(prim, shape)
        for dim in SHAPES[shape]:
            _set(prim[0], dim, _fmt(r[dim]))
        _set(obj, "mass", _fmt(r["mass"]))
        _set(obj, "material", str(r["material"]))
        pos = obj.find("relativePosition")
        for col, tag in POSITION.items():
            _set(pos, tag, _fmt(r[col] if pd.notna(r[col]) else 0.0))
        _set(obj, "quantity", str(int(r["quantity"]) if pd.notna(r["quantity"]) else 1))
        if pd.notna(r["temperature"]):
            _set(obj, "temperature", _fmt(r["temperature"]))
        sf = obj.find("scalingFactors")
        for tag in SCALING:
            _set(sf, tag, _fmt(r[tag] if pd.notna(r[tag]) else 1.0))
        color = str(r.get("color") or "#808080").lstrip("#")
        if len(color) == 6:
            c = obj.find("color")
            for k, i in (("Red", 0), ("Green", 2), ("Blue", 4)):
                _set(c, k, str(int(color[i:i + 2], 16)))
        root.append(obj)
        ids[str(r["name"])] = uid
    old_by_pair = {tuple(e.text for e in c.findall("uniqueID")): c for c in old_conns}
    template = old_conns[0] if old_conns else None
    for _, c in connections.iterrows():
        pair = (ids.get(str(c["object_1"])), ids.get(str(c["object_2"])))
        if None in pair:
            continue
        con = old_by_pair.get(pair)
        con = copy.deepcopy(con if con is not None else template) if (con is not None or template is not None) else None
        if con is None:
            con = ET.Element("connection-to")
        for el in con.findall("uniqueID"):
            con.remove(el)
        for i, uid in enumerate(pair):
            el = ET.Element("uniqueID")
            el.text = uid
            con.insert(i, el)
        _set(con, "connectionArea", _fmt(c["connectionArea"] if pd.notna(c["connectionArea"]) else 0.0))
        trig = con.find("breakUpTriggers")
        if pd.notna(c["breakUpAltitude"]):
            if trig is None:
                trig = ET.SubElement(con, "breakUpTriggers")
            _set(trig, "altitude", _fmt(c["breakUpAltitude"]))
        elif trig is not None and trig.find("altitude") is not None:
            trig.remove(trig.find("altitude"))
        root.append(con)
    ET.indent(root, space="    ")
    return tree


def write_model(tree, objects, connections, path):
    """Write objects.xml; an existing file is kept as objects.xml.bak_<time>. Returns the backup path."""
    backup = None
    if os.path.exists(path):
        backup = path + ".bak_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(path, backup)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    build_tree(tree, objects, connections).write(path, encoding="utf-8", xml_declaration=True)
    return backup


def save_as_model(tree, objects, connections, source_path, input_folder, name):
    """Save as own model input_data/<name>/SARA/REENTRY/input/ (other files of the source folder are copied)."""
    target_dir = os.path.join(input_folder, name, "SARA", "REENTRY", "input")
    if os.path.exists(os.path.join(target_dir, "objects.xml")):
        raise FileExistsError(f"Model '{name}' exists already.")
    os.makedirs(target_dir, exist_ok=True)
    for f in os.listdir(os.path.dirname(source_path)):
        src = os.path.join(os.path.dirname(source_path), f)
        if os.path.isfile(src) and f.endswith(".xml") and f != "objects.xml":
            shutil.copy2(src, os.path.join(target_dir, f))
    path = os.path.join(target_dir, "objects.xml")
    build_tree(tree, objects, connections).write(path, encoding="utf-8", xml_declaration=True)
    return path


# ---------------------------------------------------------------- 3D view
def _rotation(yaw, pitch, roll):
    y, p, r = (math.radians(float(v or 0.0)) for v in (yaw, pitch, roll))
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def _revolve(profile, n=36):
    """Surface of revolution about x: profile [(x, r), ...] -> vertices, triangles."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = [(x, r * np.cos(a), r * np.sin(a)) for x, r in profile for a in phi]
    tris = []
    for i in range(len(profile) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = a + n, b + n
            tris += [(a, b, d), (a, d, c)]
    return np.array(verts, float), tris


def _sphere(radius, n=18):
    theta = np.linspace(0, np.pi, n)
    return _revolve([(radius * np.cos(t), radius * np.sin(t)) for t in theta], 2 * n)


def _box(length, width, height):
    l, w, h = length / 2, width / 2, height / 2
    verts = np.array([(x, y, z) for x in (-l, l) for y in (-w, w) for z in (-h, h)], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return verts, faces


def primitive_mesh(row):
    """Vertices (n x 3, model frame) and triangles of one object row; None if the dimensions are missing."""
    shape = row["shape"]
    try:
        if shape == "cylinder":
            r, h = float(row["radius"]), float(row["height"])
            verts, tris = _revolve([(-h / 2, 0), (-h / 2, r), (h / 2, r), (h / 2, 0)])
        elif shape == "cone":
            r, h = float(row["radius"]), float(row["height"])
            verts, tris = _revolve([(-h / 2, 0), (-h / 2, r), (h / 2, 0)])
        elif shape == "ring":
            r, l, ri = float(row["radius"]), float(row["length"]), float(row["innerRadius"])
            verts, tris = _revolve([(-l / 2, ri), (-l / 2, r), (l / 2, r), (l / 2, ri), (-l / 2, ri)])
        elif shape == "box":
            verts, tris = _box(float(row["length"]), float(row["width"]), float(row["height"]))
        elif shape == "sphere":
            verts, tris = _sphere(float(row["radius"]))
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not np.isfinite(verts).all():
        return None
    rot = _rotation(row.get("yaw"), row.get("pitch"), row.get("roll"))
    offset = np.array([float(row.get(k) or 0.0) for k in ("x", "y", "z")])
    return verts @ rot.T + offset, tris

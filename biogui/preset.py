"""
biogui_cursor: setup presets. Save the current setup to JSON and restore it at launch,
instead of clicking it together every time. Ported from biogui_realtime's preset.py,
cut down to what cursor sessions use.

A preset holds:
  - every data source: type, interface file, connection settings (serial port / BLE
    address / TCP port ...), save path, and each signal's display and filter settings;
  - which modules are enabled (triggers, center-out task);
  - the center-out task: its config file and whether it's ticked;
  - the trigger module: its config file and whether it's ticked.

Paths inside biogui_cursor are stored relative to it. A relative save path ("filePath")
is resolved against biogui_cursor too, and its folder is created when the preset loads.

Use the "Presets" menu (Save current setup / Load preset), or launch with
`main.py --preset FILE`. main.py loads presets/default.json automatically if it exists
(`--no-preset` to skip).
"""

from __future__ import annotations

import json
import logging
import os

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from biogui.data_sources.base import DataSourceType
from biogui.modules.trigger import _loadConfigFromJson as _loadTriggerConfig
from biogui.views.data_source_config_dialog import _loadInterfaceFromFile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the biogui_cursor folder
PRESET_DIR = os.path.join(ROOT, "presets")
DEFAULT_PRESET = os.path.join(PRESET_DIR, "default.json")
MODULE_ACTIONS = {  # module key in ModuleController._modules -> menu action text
    "trigger": "Configure triggers",
    "centerOut": "Configure center-out task",
}
_SKIP = ("dataSourceType", "interfacePath", "interfaceModule", "filePath", "sigsConfigs")


def _rel(path: str) -> str:
    """Store paths inside biogui_cursor relative to it (forward slashes), others as-is."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:  # different drive
        return p.replace("\\", "/")
    return (p if r.startswith("..") else r).replace("\\", "/")


def _abs(path: str) -> str:
    return (path if os.path.isabs(path) else os.path.join(ROOT, path)).replace("\\", "/")


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):  # numpy scalar
        return x.item()
    return x


def _module_action(app, key: str) -> QAction | None:
    for menu_action in app.mainWin.menuBar().actions():
        menu = menu_action.menu()
        if menu is None:
            continue
        for a in menu.actions():
            if a.text() == MODULE_ACTIONS[key]:
                return a
    return None


# ------------------------------------------------------------------ capture ---
def capture(app) -> dict:
    sources = []
    for name, cfg in app.mainController._config.items():
        sources.append({
            "name": name,
            "dataSourceType": cfg["dataSourceType"].value,
            "interfacePath": _rel(cfg["interfacePath"]),
            "filePath": _rel(cfg["filePath"]) if cfg.get("filePath") else None,
            "settings": {k: v for k, v in cfg.items() if k not in _SKIP},
            "sigsConfigs": cfg["sigsConfigs"],
        })
    modules = {key: {} for key in app.moduleController._modules if key in MODULE_ACTIONS}
    co = app.moduleController._modules.get("centerOut")
    if co is not None:
        w = co.configWidget
        modules["centerOut"] = {
            "enabled": w.groupBox.isChecked(),
            "config": _rel(w.configPath) if w.config else None,
        }
    tr = app.moduleController._modules.get("trigger")
    if tr is not None:
        w = tr._confWidget
        modules["trigger"] = {
            "enabled": w.triggerGroupBox.isChecked(),
            "config": _rel(w.triggerConfigPathLabel.text()) if w.config else None,
        }
    return _jsonable({"version": 1, "dataSources": sources, "modules": modules})


def save(app, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(capture(app), f, indent=2)


# -------------------------------------------------------------------- apply ---
def _is_streaming(app) -> bool:
    return app.mainWin.stopStreamingButton.isEnabled()


def clear_sources(app) -> None:
    """Remove every data source through BIOGUI's own deletion path (plots, registry, tree)."""
    model = app.mainController.dataSourceModel
    for row in reversed(range(model.rowCount())):
        app.mainController._deleteDataSource(model.item(row))
    app.mainWin.startStreamingButton.setEnabled(False)
    app.mainWin.editButton.setEnabled(False)
    app.mainWin.deleteDataSourceButton.setEnabled(False)


def apply(app, preset: dict, replace: bool = False) -> list[str]:
    """
    Restore a preset. Returns a list of problems (empty if everything applied).
    replace=True removes the current data sources first; otherwise sources that already
    exist (same name) are skipped. BIOGUI keys sources by name, and a duplicate corrupts
    its registry.
    """
    if _is_streaming(app):
        return ["streaming is running: stop it before loading a preset (nothing was changed)"]
    if replace:
        clear_sources(app)
    problems = []
    for s in preset.get("dataSources", []):
        if s["name"] in app.mainController._config:
            problems.append(f"{s['name']}: already present; skipped (no duplicates)")
            continue
        path = _abs(s["interfacePath"])
        module, err = _loadInterfaceFromFile(path)
        if module is None:
            problems.append(f"{s['name']}: interface {path}: {err}")
            continue
        if set(s["sigsConfigs"]) != set(module.sigInfo):
            problems.append(f"{s['name']}: signals in the preset {sorted(s['sigsConfigs'])} don't match "
                            f"the interface {sorted(module.sigInfo)}; skipped")
            continue
        cfg = {"dataSourceType": DataSourceType(s["dataSourceType"]), "interfacePath": path,
               "interfaceModule": module, **s.get("settings", {})}
        if s.get("filePath"):
            filePath = _abs(s["filePath"])
            os.makedirs(os.path.dirname(filePath), exist_ok=True)
            cfg["filePath"] = filePath
        app.mainController._addDataSource(cfg, {k: dict(v) for k, v in s["sigsConfigs"].items()})
    if app.mainController._streamingControllers:
        # The add-source dialog does this after adding; the preset path has to as well.
        app.mainWin.startStreamingButton.setEnabled(True)

    mods = preset.get("modules", {})
    for key in MODULE_ACTIONS:
        if key in mods and key not in app.moduleController._modules:
            action = _module_action(app, key)
            if action is None:
                problems.append(f"module {key}: menu action not found")
                continue
            if not action.isChecked():
                action.trigger()  # exactly like clicking it: checks it and runs the handler

    c = mods.get("centerOut")
    co = app.moduleController._modules.get("centerOut")
    if c and co is not None:
        w = co.configWidget
        loaded = True
        if c.get("config"):
            cpath = _abs(c["config"])
            loaded = os.path.exists(cpath) and w.loadConfig(cpath, quiet=True)
            if not loaded:
                problems.append(f"center-out config {cpath}: not found or invalid")
        w.setEnabledChecked(bool(c.get("enabled", True)) and loaded)

    t = mods.get("trigger")
    tr = app.moduleController._modules.get("trigger")
    if t and tr is not None:
        w = tr._confWidget
        if t.get("config"):
            tpath = _abs(t["config"])
            config, err = _loadTriggerConfig(tpath) if os.path.exists(tpath) else (None, "file not found")
            if config is None:
                problems.append(f"trigger config {tpath}: {err}")
            else:
                w._config = config  # as its Browse button does
                w.triggerConfigPathLabel.setText(tpath)
        w.triggerGroupBox.setChecked(bool(t.get("enabled", True)))
    return problems


def load(app, path: str, quiet: bool = False, replace: bool = False) -> list[str]:
    with open(path, encoding="utf-8") as f:
        problems = apply(app, json.load(f), replace=replace)
    msg = f"preset {path} loaded" + (f" with {len(problems)} problem(s)" if problems else "")
    print(f"[biogui_cursor] {msg}", flush=True)
    for p in problems:
        print(f"[biogui_cursor]   - {p}", flush=True)
        logging.warning("preset: %s", p)
    if problems and not quiet:
        QMessageBox.warning(app.mainWin, "Preset loaded with problems", "\n".join(problems))
    return problems


# --------------------------------------------------------------------- menu ---
def install_menu(app) -> None:
    menu = app.mainWin.menuBar().addMenu("Presets")
    save_a = QAction("Save current setup as preset…", app.mainWin)
    load_a = QAction("Load preset…", app.mainWin)
    menu.addAction(save_a)
    menu.addAction(load_a)

    def on_save():
        path, _ = QFileDialog.getSaveFileName(app.mainWin, "Save setup as preset", DEFAULT_PRESET, "*.json")
        if path:
            save(app, path)
            QMessageBox.information(app.mainWin, "Preset saved",
                                    f"Saved to {path}.\n\n"
                                    + ("It will load automatically at launch." if os.path.abspath(path) == DEFAULT_PRESET
                                       else f"Launch with: main.py --preset \"{path}\""))

    def on_load():
        if _is_streaming(app):
            QMessageBox.warning(app.mainWin, "Load preset", "Stop streaming before loading a preset.")
            return
        replace = False
        if app.mainController._config:
            box = QMessageBox(QMessageBox.Question, "Load preset",
                              "Data sources are already configured.\n\n"
                              "Replace: remove them, then load the preset's sources.\n"
                              "Add: keep them and add the preset's sources, skipping any that "
                              "already exist (same name).", parent=app.mainWin)
            b_replace = box.addButton("Replace current setup", QMessageBox.AcceptRole)
            b_add = box.addButton("Add (skip duplicates)", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(b_replace)
            box.exec()
            if box.clickedButton() not in (b_replace, b_add):
                return
            replace = box.clickedButton() is b_replace
        path, _ = QFileDialog.getOpenFileName(app.mainWin, "Load preset", PRESET_DIR, "*.json")
        if path:
            load(app, path, replace=replace)

    save_a.triggered.connect(on_save)
    load_a.triggered.connect(on_load)

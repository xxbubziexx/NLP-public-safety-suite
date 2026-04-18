from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QProgressBar,
)

from generator import (
    DatasetConfig,
    PrefixGroupConfig,
    PrefixItem,
    config_to_dict,
    generate_doccano_sequence_labeling_jsonl,
    load_config_from_dict,
)


def _split_lines(s: str) -> list[str]:
    lines = []
    for ln in s.splitlines():
        ln = ln.strip()
        if ln:
            lines.append(ln)
    return lines


def _parse_int_list(s: str) -> list[int]:
    # Supports comma, space, newline separated integers.
    raw = []
    for chunk in s.replace(",", " ").split():
        if chunk.strip():
            raw.append(chunk.strip())
    return [int(x) for x in raw]


class PrefixGroupTab(QWidget):
    def __init__(self, key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = key

        root = QVBoxLayout(self)

        self.enabled_cb = QCheckBox(f"Enable {key.upper()}")
        root.addWidget(self.enabled_cb)

        # Prefix items table
        root.addWidget(QLabel("Prefixes (choose which departments to use):"))
        self.prefix_table = QTableWidget(0, 3)
        self.prefix_table.setHorizontalHeaderLabels(["Enabled", "Name", "Prefix Base"])
        self.prefix_table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.prefix_table)

        prefix_buttons = QHBoxLayout()
        self.add_prefix_btn = QPushButton("Add prefix")
        self.remove_prefix_btn = QPushButton("Remove selected")
        prefix_buttons.addWidget(self.add_prefix_btn)
        prefix_buttons.addWidget(self.remove_prefix_btn)
        root.addLayout(prefix_buttons)

        # Units config
        units_box = QVBoxLayout()
        units_box.addWidget(QLabel("Tail pool (allowed tails; comma/space separated ints):"))
        self.tail_pool_edit = QTextEdit()
        units_box.addWidget(self.tail_pool_edit)

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("Unit count min:"))
        self.unit_count_min = QSpinBox()
        self.unit_count_min.setRange(0, 999)
        range_row.addWidget(self.unit_count_min)

        range_row.addWidget(QLabel("Unit count max:"))
        self.unit_count_max = QSpinBox()
        self.unit_count_max.setRange(0, 999)
        range_row.addWidget(self.unit_count_max)
        units_box.addLayout(range_row)
        root.addLayout(units_box)

        # Templates
        root.addWidget(QLabel("Templates (one per line; must include {units} {event_type} {location}):"))
        self.templates_edit = QTextEdit()
        root.addWidget(self.templates_edit)

        # Event types
        root.addWidget(QLabel("Event types (one per line; inserted into {event_type}):"))
        self.event_types_edit = QTextEdit()
        root.addWidget(self.event_types_edit)

        self.add_prefix_btn.clicked.connect(self._add_prefix_row)
        self.remove_prefix_btn.clicked.connect(self._remove_selected_prefix_rows)

    def _add_prefix_row(self) -> None:
        row = self.prefix_table.rowCount()
        self.prefix_table.insertRow(row)
        enabled_item = QTableWidgetItem()
        enabled_item.setCheckState(Qt.CheckState.Unchecked)  # unchecked by default
        self.prefix_table.setItem(row, 0, enabled_item)
        self.prefix_table.setItem(row, 1, QTableWidgetItem(""))
        self.prefix_table.setItem(row, 2, QTableWidgetItem("0"))

    def _remove_selected_prefix_rows(self) -> None:
        selected = set()
        for idx in self.prefix_table.selectionModel().selectedRows():
            selected.add(idx.row())

        for row in sorted(selected, reverse=True):
            self.prefix_table.removeRow(row)

    def set_from_group_config(self, g: PrefixGroupConfig) -> None:
        self.enabled_cb.setChecked(g.enabled)

        self.prefix_table.setRowCount(0)
        for it in g.prefix_items:
            row = self.prefix_table.rowCount()
            self.prefix_table.insertRow(row)

            enabled_item = QTableWidgetItem()
            enabled_item.setCheckState(
                Qt.CheckState.Checked if it.enabled else Qt.CheckState.Unchecked
            )
            self.prefix_table.setItem(row, 0, enabled_item)

            self.prefix_table.setItem(row, 1, QTableWidgetItem(it.name))
            self.prefix_table.setItem(row, 2, QTableWidgetItem(str(it.prefix_base)))

        self.unit_count_min.setValue(g.unit_count_min)
        self.unit_count_max.setValue(g.unit_count_max)

        self.tail_pool_edit.setPlainText(", ".join(str(x) for x in g.tail_pool))
        self.templates_edit.setPlainText("\n".join(g.templates))
        self.event_types_edit.setPlainText("\n".join(g.event_types))

    def get_group_config_from_ui(self) -> PrefixGroupConfig:
        prefix_items: list[PrefixItem] = []
        for r in range(self.prefix_table.rowCount()):
            enabled_item = self.prefix_table.item(r, 0)
            enabled = (
                enabled_item.checkState() == Qt.CheckState.Checked if enabled_item else True
            )

            name_item = self.prefix_table.item(r, 1)
            name = name_item.text().strip() if name_item else ""

            base_item = self.prefix_table.item(r, 2)
            base_text = base_item.text().strip() if base_item else "0"
            prefix_base = int(base_text) if base_text else 0

            if name:
                prefix_items.append(PrefixItem(name=name, prefix_base=prefix_base, enabled=enabled))

        tail_pool = _parse_int_list(self.tail_pool_edit.toPlainText())
        templates = _split_lines(self.templates_edit.toPlainText())
        event_types = _split_lines(self.event_types_edit.toPlainText())

        return PrefixGroupConfig(
            enabled=self.enabled_cb.isChecked(),
            key=self.key,
            prefix_items=prefix_items,
            unit_count_min=int(self.unit_count_min.value()),
            unit_count_max=int(self.unit_count_max.value()),
            tail_pool=tail_pool,
            templates=templates,
            event_types=event_types,
        )


class GenerateWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(
        self,
        cfg: DatasetConfig,
        length: int,
        seed: int | None,
        output_path: Path,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.length = length
        self.seed = seed
        self.output_path = output_path

    def run(self) -> None:
        try:
            out = generate_doccano_sequence_labeling_jsonl(
                self.cfg,
                length=self.length,
                seed=self.seed,
                output_path=self.output_path,
                progress_callback=lambda cur, total: self.progress.emit(cur, total),
            )
            self.finished.emit(f"Generated {out} records -> {self.output_path}")
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dataset Generator (Doccano SequenceLabeling)")
        self.resize(1200, 800)

        self.root = QWidget()
        self.setCentralWidget(self.root)
        root_layout = QVBoxLayout(self.root)

        # Prefix groups tabs
        self.group_tabs = QTabWidget()
        self.tabs: dict[str, PrefixGroupTab] = {}
        for key in ["fire", "ems", "pd"]:
            tab = PrefixGroupTab(key)
            self.tabs[key] = tab
            self.group_tabs.addTab(tab, key.upper())
        root_layout.addWidget(self.group_tabs)

        # Locations
        root_layout.addWidget(QLabel("Global locations bank (one per line; inserted into {location}):"))
        self.locations_edit = QTextEdit()
        root_layout.addWidget(self.locations_edit, 1)

        # Dataset controls
        controls = QHBoxLayout()
        root_layout.addLayout(controls)

        controls_left = QVBoxLayout()
        controls.addLayout(controls_left)

        controls_left.addWidget(QLabel("Dataset length (#records):"))
        self.length_spin = QSpinBox()
        self.length_spin.setRange(1, 10_000_000)
        self.length_spin.setValue(500)
        controls_left.addWidget(self.length_spin)

        controls_left.addWidget(QLabel("Seed (optional; blank = random):"))
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("e.g. 42")
        controls_left.addWidget(self.seed_edit)

        out_box = QVBoxLayout()
        controls.addLayout(out_box)

        out_row = QHBoxLayout()
        out_box.addWidget(QLabel("Output JSONL path:"))
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Choose where to write the JSONL file...")
        out_row.addWidget(self.output_edit, 1)
        self.browse_output_btn = QPushButton("Browse")
        out_row.addWidget(self.browse_output_btn)
        out_box.addLayout(out_row)

        self.generate_btn = QPushButton("Generate")
        self.cancel_btn = QPushButton("Cancel (best-effort)")
        self.cancel_btn.setEnabled(False)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.generate_btn)
        btn_row.addWidget(self.cancel_btn)
        out_box.addLayout(btn_row)

        self.progress = QProgressBar()
        root_layout.addWidget(self.progress)
        self.status_log = QTextEdit()
        self.status_log.setReadOnly(True)
        root_layout.addWidget(self.status_log, 1)

        # Config load/save
        config_row = QHBoxLayout()
        root_layout.addLayout(config_row)
        self.load_config_btn = QPushButton("Load config")
        self.save_config_btn = QPushButton("Save config")
        config_row.addWidget(self.load_config_btn)
        config_row.addWidget(self.save_config_btn)

        self.load_config_btn.clicked.connect(self._load_config_clicked)
        self.save_config_btn.clicked.connect(self._save_config_clicked)
        self.browse_output_btn.clicked.connect(self._browse_output_clicked)
        self.generate_btn.clicked.connect(self._generate_clicked)
        self.cancel_btn.clicked.connect(self._cancel_clicked)

        self.worker: GenerateWorker | None = None
        self._set_default_output()

        self._load_default_config()

    def _set_default_output(self) -> None:
        default_out = Path(__file__).resolve().parent / "output.jsonl"
        self.output_edit.setText(str(default_out))

    def _log(self, msg: str) -> None:
        self.status_log.append(msg)

    def _load_default_config(self) -> None:
        cfg_path = Path(__file__).resolve().parent / "default_config.json"
        try:
            if cfg_path.exists():
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                cfg = load_config_from_dict(raw)
                self._apply_config(cfg)
                self._log("Loaded default config.")
        except Exception as e:
            QMessageBox.warning(self, "Config load error", str(e))

    def _apply_config(self, cfg: DatasetConfig) -> None:
        self.locations_edit.setPlainText("\n".join(cfg.locations))

        for key, tab in self.tabs.items():
            g = cfg.prefix_groups.get(key)
            if g:
                tab.set_from_group_config(g)

    def _get_config_from_ui(self) -> DatasetConfig:
        locations = _split_lines(self.locations_edit.toPlainText())
        if not locations:
            raise ValueError("locations bank is empty.")

        prefix_groups_dict: dict[str, Any] = {}
        for key, tab in self.tabs.items():
            g = tab.get_group_config_from_ui()
            prefix_groups_dict[key] = {
                "enabled": g.enabled,
                "key": g.key,
                "unit_count_min": g.unit_count_min,
                "unit_count_max": g.unit_count_max,
                "tail_pool": g.tail_pool,
                "templates": g.templates,
                "event_types": g.event_types,
                "prefix_items": [
                    {"name": it.name, "prefix_base": it.prefix_base, "enabled": it.enabled}
                    for it in g.prefix_items
                ],
            }

        config_dict = {"metadata": {"version": 1}, "locations": locations, "prefix_groups": prefix_groups_dict}
        return load_config_from_dict(config_dict)

    def _load_config_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load config", "", "JSON files (*.json)")
        if not path:
            return
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            cfg = load_config_from_dict(raw)
            self._apply_config(cfg)
            self._log(f"Loaded config: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Config load error", str(e))

    def _save_config_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save config", "", "JSON files (*.json)")
        if not path:
            return
        try:
            cfg = self._get_config_from_ui()
            raw = config_to_dict(cfg)
            Path(path).write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log(f"Saved config: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Config save error", str(e))

    def _browse_output_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Output JSONL", "", "JSONL files (*.jsonl)")
        if path:
            self.output_edit.setText(path)

    def _generate_clicked(self) -> None:
        try:
            if self.worker and self.worker.isRunning():
                QMessageBox.information(self, "Working", "Generation is already running.")
                return

            cfg = self._get_config_from_ui()
            length = int(self.length_spin.value())

            seed_text = self.seed_edit.text().strip()
            seed = int(seed_text) if seed_text else None

            output_path = Path(self.output_edit.text().strip())
            if not output_path.parent.exists():
                output_path.parent.mkdir(parents=True, exist_ok=True)

            self.progress.setValue(0)
            self.generate_btn.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self._log(f"Generating {length} records...")

            self.worker = GenerateWorker(cfg, length=length, seed=seed, output_path=output_path)
            self.worker.progress.connect(self._on_progress)
            self.worker.finished.connect(self._on_finished)
            self.worker.error.connect(self._on_error)
            self.worker.start()
        except Exception as e:
            QMessageBox.warning(self, "Generate error", str(e))

    def _on_progress(self, cur: int, total: int) -> None:
        pct = int((cur / total) * 100) if total else 0
        self.progress.setValue(pct)

    def _on_finished(self, msg: str) -> None:
        self.generate_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setValue(100)
        self._log(msg)

    def _on_error(self, msg: str) -> None:
        self.generate_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._log(f"Error: {msg}")
        QMessageBox.warning(self, "Generation failed", msg)

    def _cancel_clicked(self) -> None:
        # Best-effort: QThread interruption support would require checks inside generator loop.
        # We keep it non-destructive for now.
        QMessageBox.information(
            self,
            "Cancel",
            "Cancel is best-effort. For immediate stop, we need an interruption check inside the generator loop.",
        )


def main() -> None:
    import sys

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()


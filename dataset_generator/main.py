from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from generator import (
    BUILTIN_ENTITY_PLACEHOLDERS,
    DEFAULT_SEQ_LABEL,
    CustomBank,
    DatasetConfig,
    PrefixGroupConfig,
    PrefixItem,
    TemplateEntry,
    config_to_dict,
    generate_dataset_jsonl,
    generate_single_sample,
    get_available_ner_labels,
    get_available_seq_labels,
    load_config_from_dict,
    template_has_placeholders,
)


def apply_app_theme(app: QApplication) -> None:
    """Permanent dark theme: Fusion + dark palette (no system light mode)."""
    app.setStyle("Fusion")
    pal = QPalette()
    disabled = QColor(145, 145, 145)
    text = QColor(235, 235, 235)
    pal.setColor(QPalette.ColorRole.Window, QColor(40, 40, 40))
    pal.setColor(QPalette.ColorRole.WindowText, text)
    pal.setColor(QPalette.ColorRole.Base, QColor(30, 30, 30))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(45, 45, 45))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(35, 35, 35))
    pal.setColor(QPalette.ColorRole.ToolTipText, text)
    pal.setColor(QPalette.ColorRole.Text, text)
    pal.setColor(QPalette.ColorRole.Button, QColor(55, 55, 55))
    pal.setColor(QPalette.ColorRole.ButtonText, text)
    pal.setColor(QPalette.ColorRole.BrightText, QColor(255, 70, 70))
    pal.setColor(QPalette.ColorRole.Link, QColor(110, 175, 235))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    pal.setColor(QPalette.ColorRole.PlaceholderText, disabled)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled)
    app.setPalette(pal)


def _split_lines(s: str) -> list[str]:
    return [ln.strip() for ln in s.splitlines() if ln.strip()]


def _parse_int_list(s: str) -> list[int]:
    raw = [chunk.strip() for chunk in s.replace(",", " ").split() if chunk.strip()]
    return [int(x) for x in raw]


class AddCustomNerBankDialog(QDialog):
    """Dialog to register a new {placeholder} -> LABEL bank."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Custom NER Label Bank")
        self.resize(420, 300)
        lo = QVBoxLayout(self)

        form = QFormLayout()
        self.placeholder_edit = QLineEdit()
        self.placeholder_edit.setPlaceholderText("e.g. highway (inserted as {highway})")
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("e.g. HIGHWAY")
        form.addRow("Placeholder key:", self.placeholder_edit)
        form.addRow("NER label name:", self.label_edit)
        lo.addLayout(form)

        lo.addWidget(QLabel("Sample values (one per line):"))
        self.values_edit = QTextEdit()
        lo.addWidget(self.values_edit, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lo.addWidget(buttons)

    def get_bank(self) -> CustomBank | None:
        key = self.placeholder_edit.text().strip().strip("{}").replace(" ", "_")
        lbl = self.label_edit.text().strip().upper().replace(" ", "_")
        vals = _split_lines(self.values_edit.toPlainText())
        if not key or not lbl:
            return None
        return CustomBank(placeholder=key, label=lbl, values=vals)


class BulkPasteDialog(QDialog):
    """Dialog to paste multiple templates at once with a shared sequence label."""

    def __init__(self, seq_labels: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Bulk Add Templates")
        self.resize(520, 340)
        lo = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel("Sequence class:"))
        self.seq_combo = QComboBox()
        self.seq_combo.addItems(seq_labels)
        top.addWidget(self.seq_combo, 1)
        self.ner_cb = QCheckBox("NER Labeled")
        self.ner_cb.setChecked(True)
        top.addWidget(self.ner_cb)
        lo.addLayout(top)

        lo.addWidget(QLabel("Paste one template per line:"))
        self.text_edit = QTextEdit()
        lo.addWidget(self.text_edit, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lo.addWidget(buttons)

    def get_entries(self) -> list[TemplateEntry]:
        seq_lbl = self.seq_combo.currentText().strip() or DEFAULT_SEQ_LABEL
        ner_ok = self.ner_cb.isChecked()
        return [
            TemplateEntry(text=line, seq_label=seq_lbl, ner_labeled=ner_ok)
            for line in _split_lines(self.text_edit.toPlainText())
        ]


class PrefixGroupTab(QWidget):
    def __init__(
        self,
        key: str,
        owner_window: MainWindow,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = key
        self.owner_window = owner_window
        self._seq_labels: list[str] = []
        self._custom_banks: dict[str, CustomBank] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # ---- Sub-tab 1: Units & prefixes ----
        head = QHBoxLayout()
        self.enabled_cb = QCheckBox(f"Enable {key.upper()}")
        head.addWidget(self.enabled_cb)
        head.addStretch(1)
        head.addWidget(QLabel("Unit count min:"))
        self.unit_count_min = QSpinBox()
        self.unit_count_min.setRange(0, 999)
        head.addWidget(self.unit_count_min)
        head.addWidget(QLabel("max:"))
        self.unit_count_max = QSpinBox()
        self.unit_count_max.setRange(0, 999)
        head.addWidget(self.unit_count_max)

        mid = QHBoxLayout()
        prefix_col = QVBoxLayout()
        prefix_col.addWidget(QLabel("Prefixes (departments):"))
        self.prefix_table = QTableWidget(0, 3)
        self.prefix_table.setHorizontalHeaderLabels(["On", "Name", "Prefix base"])
        prefix_hdr = self.prefix_table.horizontalHeader()
        prefix_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        prefix_hdr.setStretchLastSection(True)
        self.prefix_table.setColumnWidth(0, 44)
        self.prefix_table.setColumnWidth(1, 220)
        self.prefix_table.setColumnWidth(2, 110)
        self.prefix_table.setMinimumHeight(160)
        prefix_col.addWidget(self.prefix_table, 1)

        prefix_buttons = QHBoxLayout()
        self.add_prefix_btn = QPushButton("Add prefix")
        self.remove_prefix_btn = QPushButton("Remove selected")
        prefix_buttons.addWidget(self.add_prefix_btn)
        prefix_buttons.addWidget(self.remove_prefix_btn)
        prefix_col.addLayout(prefix_buttons)
        mid.addLayout(prefix_col, 2)

        tail_col = QVBoxLayout()
        tail_col.addWidget(QLabel("Tail pool (comma/space ints):"))
        self.tail_pool_edit = QTextEdit()
        self.tail_pool_edit.setMinimumHeight(120)
        self.tail_pool_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        tail_col.addWidget(self.tail_pool_edit, 1)
        mid.addLayout(tail_col, 1)

        units_page = QWidget()
        units_lo = QVBoxLayout(units_page)
        units_lo.setContentsMargins(0, 0, 0, 0)
        units_lo.setSpacing(12)
        units_lo.addLayout(head)
        units_lo.addLayout(mid, 1)

        # ---- Sub-tab 2: Structured Templates, Available Labels Palette & Event Types ----
        text_page = QWidget()
        text_lo = QVBoxLayout(text_page)
        text_lo.setContentsMargins(0, 0, 0, 0)
        text_lo.setSpacing(8)

        upper_row = QHBoxLayout()
        upper_row.setSpacing(10)

        # Left: Templates table + active editor
        tmpl_col = QVBoxLayout()
        tmpl_col.addWidget(
            QLabel("Templates (double-click to edit, or select a row and edit below):")
        )
        self.templates_table = QTableWidget(0, 4)
        self.templates_table.setHorizontalHeaderLabels(
            ["Template Text", "Sequence Label", "NER Labeled", "Note"]
        )
        hdr = self.templates_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(True)
        self.templates_table.setColumnWidth(0, 460)
        self.templates_table.setColumnWidth(1, 170)
        self.templates_table.setColumnWidth(2, 90)
        self.templates_table.setColumnWidth(3, 180)
        self.templates_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.templates_table.setMinimumHeight(200)
        tmpl_col.addWidget(self.templates_table, 1)

        # Quick single-row text bar (lets cursor insertion work cleanly!)
        edit_row = QHBoxLayout()
        edit_row.addWidget(QLabel("Active template:"))
        self.active_tmpl_edit = QLineEdit()
        self.active_tmpl_edit.setPlaceholderText("Select a template row above to edit or insert labels...")
        edit_row.addWidget(self.active_tmpl_edit, 1)
        tmpl_col.addLayout(edit_row)

        tmpl_btns = QHBoxLayout()
        self.add_tmpl_btn = QPushButton("Add template")
        self.dup_tmpl_btn = QPushButton("Duplicate")
        self.del_tmpl_btn = QPushButton("Delete selected")
        self.bulk_tmpl_btn = QPushButton("Bulk paste…")
        tmpl_btns.addWidget(self.add_tmpl_btn)
        tmpl_btns.addWidget(self.dup_tmpl_btn)
        tmpl_btns.addWidget(self.del_tmpl_btn)
        tmpl_btns.addWidget(self.bulk_tmpl_btn)
        tmpl_col.addLayout(tmpl_btns)

        upper_row.addLayout(tmpl_col, 3)

        # Right: Available Labels Palette (NER Placeholders + Sequence Classes)
        palette_box = QGroupBox("Available Labels (click to add)")
        palette_box.setFixedWidth(250)
        pal_lo = QVBoxLayout(palette_box)
        pal_lo.setSpacing(6)

        pal_lo.addWidget(QLabel("NER Placeholders (insert into template):"))
        self.ner_palette_container = QVBoxLayout()
        self.ner_palette_container.setSpacing(4)
        pal_lo.addLayout(self.ner_palette_container)
        self.add_custom_ner_btn = QPushButton("+ Add custom NER label…")
        pal_lo.addWidget(self.add_custom_ner_btn)

        pal_lo.addSpacing(8)
        pal_lo.addWidget(QLabel("Sequence Classes (assign to row):"))
        self.seq_palette_container = QVBoxLayout()
        self.seq_palette_container.setSpacing(4)
        pal_lo.addLayout(self.seq_palette_container)
        self.add_seq_lbl_btn = QPushButton("+ Add sequence label…")
        pal_lo.addWidget(self.add_seq_lbl_btn)
        pal_lo.addStretch(1)

        upper_row.addWidget(palette_box, 0)
        text_lo.addLayout(upper_row, 3)

        evt_col = QVBoxLayout()
        evt_col.addWidget(QLabel("Event types ({event_type}); one per line:"))
        self.event_types_edit = QTextEdit()
        self.event_types_edit.setMinimumHeight(90)
        self.event_types_edit.setMaximumHeight(130)
        evt_col.addWidget(self.event_types_edit)
        text_lo.addLayout(evt_col, 1)

        dept_section_tabs = QTabWidget()
        dept_section_tabs.addTab(text_page, "Templates, Labels & Types")
        dept_section_tabs.addTab(units_page, "Units & Prefixes")
        root.addWidget(dept_section_tabs, 1)

        # Signals
        self.add_prefix_btn.clicked.connect(self._add_prefix_row)
        self.remove_prefix_btn.clicked.connect(self._remove_selected_prefix_rows)
        self.add_tmpl_btn.clicked.connect(self._add_template_row)
        self.dup_tmpl_btn.clicked.connect(self._duplicate_template_row)
        self.del_tmpl_btn.clicked.connect(self._delete_selected_template_rows)
        self.bulk_tmpl_btn.clicked.connect(self._bulk_paste_templates)
        self.templates_table.itemSelectionChanged.connect(self._sync_active_editor_from_table)
        self.templates_table.itemChanged.connect(self._on_table_item_changed)
        self.active_tmpl_edit.textEdited.connect(self._on_active_text_edited)
        self.add_custom_ner_btn.clicked.connect(self.owner_window.prompt_add_custom_ner_bank)
        self.add_seq_lbl_btn.clicked.connect(self.owner_window.prompt_add_seq_label)

    def _clear_layout(self, layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def refresh_label_palettes(
        self,
        seq_labels: list[str],
        custom_banks: dict[str, CustomBank],
    ) -> None:
        self._seq_labels = list(seq_labels)
        self._custom_banks = dict(custom_banks)

        # Update NER palette buttons
        self._clear_layout(self.ner_palette_container)
        temp_cfg = DatasetConfig(
            prefix_groups={},
            locations=[],
            addresses=[],
            statuses=[],
            seq_labels=seq_labels,
            custom_banks=custom_banks,
        )
        for info in get_available_ner_labels(temp_cfg):
            btn = QPushButton(f"{info['token']}  →  {info['label']}")
            btn.setStyleSheet("text-align: left; padding: 4px 8px;")
            token = info["token"]
            btn.clicked.connect(lambda _=False, tok=token: self._insert_placeholder(tok))
            self.ner_palette_container.addWidget(btn)

        # Update Sequence Class palette buttons
        self._clear_layout(self.seq_palette_container)
        for lbl in self._seq_labels:
            btn = QPushButton(lbl)
            btn.setStyleSheet("text-align: left; padding: 4px 8px;")
            btn.clicked.connect(lambda _=False, sl=lbl: self._assign_seq_label_to_selected(sl))
            self.seq_palette_container.addWidget(btn)

        # Refresh combo boxes inside templates_table without losing selection
        for r in range(self.templates_table.rowCount()):
            combo = self.templates_table.cellWidget(r, 1)
            if isinstance(combo, QComboBox):
                cur = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                items = list(self._seq_labels)
                if cur and cur not in items:
                    items.append(cur)
                combo.addItems(items)
                if cur:
                    combo.setCurrentText(cur)
                combo.blockSignals(False)
            self._update_row_note(r)

    def _insert_placeholder(self, token: str) -> None:
        row = self.templates_table.currentRow()
        if row < 0:
            self._add_template_row()
            row = self.templates_table.rowCount() - 1
            self.templates_table.selectRow(row)
        self.active_tmpl_edit.insert(token)
        self._on_active_text_edited(self.active_tmpl_edit.text())
        self.active_tmpl_edit.setFocus()

    def _assign_seq_label_to_selected(self, seq_label: str) -> None:
        rows = sorted({idx.row() for idx in self.templates_table.selectionModel().selectedRows()})
        if not rows and self.templates_table.currentRow() >= 0:
            rows = [self.templates_table.currentRow()]
        for r in rows:
            combo = self.templates_table.cellWidget(r, 1)
            if isinstance(combo, QComboBox):
                if combo.findText(seq_label) == -1:
                    combo.addItem(seq_label)
                combo.setCurrentText(seq_label)

    def _sync_active_editor_from_table(self) -> None:
        row = self.templates_table.currentRow()
        if row < 0:
            self.active_tmpl_edit.blockSignals(True)
            self.active_tmpl_edit.clear()
            self.active_tmpl_edit.blockSignals(False)
            return
        item = self.templates_table.item(row, 0)
        txt = item.text() if item else ""
        if self.active_tmpl_edit.text() != txt:
            self.active_tmpl_edit.blockSignals(True)
            self.active_tmpl_edit.setText(txt)
            self.active_tmpl_edit.blockSignals(False)

    def _on_active_text_edited(self, new_text: str) -> None:
        row = self.templates_table.currentRow()
        if row < 0:
            return
        item = self.templates_table.item(row, 0)
        if item and item.text() != new_text:
            item.setText(new_text)
        self._update_row_note(row)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            if item.row() == self.templates_table.currentRow():
                if self.active_tmpl_edit.text() != item.text():
                    self.active_tmpl_edit.blockSignals(True)
                    self.active_tmpl_edit.setText(item.text())
                    self.active_tmpl_edit.blockSignals(False)
            self._update_row_note(item.row())
        elif item.column() == 2:
            self._update_row_note(item.row())

    def _update_row_note(self, row: int) -> None:
        text_item = self.templates_table.item(row, 0)
        ner_item = self.templates_table.item(row, 2)
        if text_item is None or ner_item is None:
            return
        txt = text_item.text().strip()
        ner_on = ner_item.checkState() == Qt.CheckState.Checked
        has_ph = template_has_placeholders(txt, self._custom_banks)
        if not ner_on:
            note = "Seq-only (NER masked)"
            color = QColor(140, 195, 255)
        elif has_ph:
            note = "OK"
            color = QColor(145, 220, 145)
        else:
            note = "No {placeholders} -> trains all-O"
            color = QColor(245, 195, 95)

        self.templates_table.blockSignals(True)
        note_item = self.templates_table.item(row, 3)
        if note_item is None:
            note_item = QTableWidgetItem(note)
            note_item.setFlags(note_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.templates_table.setItem(row, 3, note_item)
        else:
            note_item.setText(note)
        note_item.setForeground(color)
        self.templates_table.blockSignals(False)

    def _insert_template_row(self, entry: TemplateEntry) -> None:
        self.templates_table.blockSignals(True)
        row = self.templates_table.rowCount()
        self.templates_table.insertRow(row)

        txt_item = QTableWidgetItem(entry.text)
        self.templates_table.setItem(row, 0, txt_item)

        combo = QComboBox()
        items = list(self._seq_labels) if self._seq_labels else [DEFAULT_SEQ_LABEL]
        if entry.seq_label and entry.seq_label not in items:
            items.append(entry.seq_label)
        combo.addItems(items)
        combo.setCurrentText(entry.seq_label or items[0])
        self.templates_table.setCellWidget(row, 1, combo)

        ner_item = QTableWidgetItem()
        ner_item.setFlags(
            Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )
        ner_item.setCheckState(
            Qt.CheckState.Checked if entry.ner_labeled else Qt.CheckState.Unchecked
        )
        self.templates_table.setItem(row, 2, ner_item)
        self.templates_table.blockSignals(False)
        self._update_row_note(row)

    def _add_template_row(self) -> None:
        default_cls = self._seq_labels[0] if self._seq_labels else DEFAULT_SEQ_LABEL
        self._insert_template_row(TemplateEntry(text="", seq_label=default_cls, ner_labeled=True))
        new_row = self.templates_table.rowCount() - 1
        self.templates_table.selectRow(new_row)
        self._sync_active_editor_from_table()
        self.active_tmpl_edit.setFocus()

    def _duplicate_template_row(self) -> None:
        row = self.templates_table.currentRow()
        if row < 0:
            return
        entries = self._get_template_entries()
        if 0 <= row < len(entries):
            self._insert_template_row(entries[row])
            self.templates_table.selectRow(self.templates_table.rowCount() - 1)

    def _delete_selected_template_rows(self) -> None:
        selected = {idx.row() for idx in self.templates_table.selectionModel().selectedRows()}
        if not selected and self.templates_table.currentRow() >= 0:
            selected = {self.templates_table.currentRow()}
        for row in sorted(selected, reverse=True):
            self.templates_table.removeRow(row)
        self._sync_active_editor_from_table()

    def _bulk_paste_templates(self) -> None:
        dlg = BulkPasteDialog(self._seq_labels or [DEFAULT_SEQ_LABEL], self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for entry in dlg.get_entries():
                self._insert_template_row(entry)

    def _get_template_entries(self) -> list[TemplateEntry]:
        out: list[TemplateEntry] = []
        for r in range(self.templates_table.rowCount()):
            txt_item = self.templates_table.item(r, 0)
            txt = txt_item.text().strip() if txt_item else ""
            if not txt:
                continue
            combo = self.templates_table.cellWidget(r, 1)
            seq_lbl = combo.currentText().strip() if isinstance(combo, QComboBox) else DEFAULT_SEQ_LABEL
            ner_item = self.templates_table.item(r, 2)
            ner_on = ner_item.checkState() == Qt.CheckState.Checked if ner_item else True
            out.append(TemplateEntry(text=txt, seq_label=seq_lbl, ner_labeled=ner_on))
        return out

    def _add_prefix_row(self) -> None:
        row = self.prefix_table.rowCount()
        self.prefix_table.insertRow(row)
        enabled_item = QTableWidgetItem()
        enabled_item.setCheckState(Qt.CheckState.Unchecked)
        self.prefix_table.setItem(row, 0, enabled_item)
        self.prefix_table.setItem(row, 1, QTableWidgetItem(""))
        self.prefix_table.setItem(row, 2, QTableWidgetItem("0"))

    def _remove_selected_prefix_rows(self) -> None:
        selected = {idx.row() for idx in self.prefix_table.selectionModel().selectedRows()}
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

        self.templates_table.setRowCount(0)
        for t in g.templates:
            self._insert_template_row(t)
        self._sync_active_editor_from_table()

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

        return PrefixGroupConfig(
            enabled=self.enabled_cb.isChecked(),
            key=self.key,
            prefix_items=prefix_items,
            unit_count_min=int(self.unit_count_min.value()),
            unit_count_max=int(self.unit_count_max.value()),
            tail_pool=_parse_int_list(self.tail_pool_edit.toPlainText()),
            templates=self._get_template_entries(),
            event_types=_split_lines(self.event_types_edit.toPlainText()),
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
        asr_noise_prob: float,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.length = length
        self.seed = seed
        self.output_path = output_path
        self.asr_noise_prob = asr_noise_prob

    def run(self) -> None:
        try:
            out = generate_dataset_jsonl(
                self.cfg,
                length=self.length,
                seed=self.seed,
                output_path=self.output_path,
                asr_noise_prob=self.asr_noise_prob,
                progress_callback=lambda cur, total: self.progress.emit(cur, total),
            )
            self.finished.emit(f"Generated {out} multi-task records -> {self.output_path}")
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dataset Generator (ModernBERT NER + Sequence Classification)")
        self.resize(1440, 880)
        self.setMinimumSize(1080, 660)

        self._seq_labels: list[str] = []
        self._custom_banks: dict[str, CustomBank] = {}

        self.root = QWidget()
        self.setCentralWidget(self.root)
        root_layout = QVBoxLayout(self.root)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        main_row = QHBoxLayout()
        main_row.setSpacing(14)
        root_layout.addLayout(main_row, 1)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.main_tabs = QTabWidget()

        # ---- Tab 1: Departments (PD / FIRE / EMS) ----
        dept_page = QWidget()
        dept_lo = QVBoxLayout(dept_page)
        dept_lo.setContentsMargins(4, 8, 4, 4)
        self.group_tabs = QTabWidget()
        self.tabs: dict[str, PrefixGroupTab] = {}
        for key in ["pd", "fire", "ems"]:
            tab = PrefixGroupTab(key, owner_window=self)
            self.tabs[key] = tab
            self.group_tabs.addTab(tab, key.upper())
        dept_lo.addWidget(self.group_tabs, 1)
        self.main_tabs.addTab(dept_page, "Departments")

        # ---- Tab 2: Built-in Banks (Locations, Addresses, Statuses) ----
        loc_page = QWidget()
        loc_lo = QVBoxLayout(loc_page)
        loc_lo.setContentsMargins(6, 8, 6, 6)
        loc_lo.setSpacing(8)
        loc_lo.addWidget(QLabel("Landmarks / intersections / highways ({location} → LOC); one per line:"))
        self.locations_edit = QTextEdit()
        self.locations_edit.setMinimumHeight(120)
        loc_lo.addWidget(self.locations_edit, 1)

        loc_lo.addWidget(QLabel("Explicit street addresses ({address} → ADDRESS); one per line:"))
        self.addresses_edit = QTextEdit()
        self.addresses_edit.setMinimumHeight(120)
        loc_lo.addWidget(self.addresses_edit, 1)

        loc_lo.addWidget(QLabel("Unit / dispatch status ({status} → STATUS); one per line:"))
        self.statuses_edit = QTextEdit()
        self.statuses_edit.setMinimumHeight(90)
        loc_lo.addWidget(self.statuses_edit, 1)
        self.main_tabs.addTab(loc_page, "Built-in Banks")

        # ---- Tab 3: Noise / Garbled & Sequence Class Weights ----
        noise_page = QWidget()
        noise_lo = QVBoxLayout(noise_page)
        noise_lo.setContentsMargins(6, 8, 6, 6)
        noise_lo.setSpacing(8)

        noise_lo.addWidget(
            QLabel("Global NOISE_OR_GARBLED templates (static, Whisper hallucinations, garbled clips):")
        )
        self.noise_edit = QTextEdit()
        self.noise_edit.setMinimumHeight(160)
        noise_lo.addWidget(self.noise_edit, 1)

        seq_head = QHBoxLayout()
        seq_head.addWidget(QLabel("Sequence Classification Labels & Sampling Weights:"))
        seq_head.addStretch(1)
        self.add_seq_weight_btn = QPushButton("+ Add sequence label…")
        seq_head.addWidget(self.add_seq_weight_btn)
        noise_lo.addLayout(seq_head)

        self.seq_weights_table = QTableWidget(0, 2)
        self.seq_weights_table.setHorizontalHeaderLabels(["Sequence Label", "Sampling Weight"])
        seq_hdr = self.seq_weights_table.horizontalHeader()
        seq_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        seq_hdr.setStretchLastSection(True)
        self.seq_weights_table.setColumnWidth(0, 360)
        self.seq_weights_table.setColumnWidth(1, 140)
        self.seq_weights_table.setMaximumHeight(220)
        noise_lo.addWidget(self.seq_weights_table)
        self.main_tabs.addTab(noise_page, "Noise & Seq Classes")

        # ---- Tab 4: Custom NER Label Banks ----
        custom_page = QWidget()
        custom_lo = QVBoxLayout(custom_page)
        custom_lo.setContentsMargins(6, 8, 6, 6)
        custom_lo.setSpacing(8)

        cb_head = QHBoxLayout()
        cb_head.addWidget(QLabel("Custom {placeholder} → NER LABEL banks:"))
        cb_head.addStretch(1)
        self.add_bank_btn = QPushButton("+ Add custom NER bank…")
        self.del_bank_btn = QPushButton("Remove selected bank")
        cb_head.addWidget(self.add_bank_btn)
        cb_head.addWidget(self.del_bank_btn)
        custom_lo.addLayout(cb_head)

        self.custom_banks_table = QTableWidget(0, 3)
        self.custom_banks_table.setHorizontalHeaderLabels(["Placeholder", "NER Label", "Values (one per line / semicolon)"])
        cb_hdr = self.custom_banks_table.horizontalHeader()
        cb_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        cb_hdr.setStretchLastSection(True)
        self.custom_banks_table.setColumnWidth(0, 140)
        self.custom_banks_table.setColumnWidth(1, 140)
        self.custom_banks_table.setColumnWidth(2, 420)
        custom_lo.addWidget(self.custom_banks_table, 1)
        self.main_tabs.addTab(custom_page, "Custom NER Labels")

        left_layout.addWidget(self.main_tabs, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(left_panel)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        main_row.addWidget(scroll, 1)

        # ---- Right Sidebar ----
        sidebar = QWidget()
        sidebar.setFixedWidth(360)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(12)

        run_box = QGroupBox("Generate Multi-Task Dataset")
        run_layout = QVBoxLayout(run_box)
        run_layout.setSpacing(10)

        len_seed = QHBoxLayout()
        len_seed.addWidget(QLabel("# records:"))
        self.length_spin = QSpinBox()
        self.length_spin.setRange(1, 10_000_000)
        self.length_spin.setValue(1000)
        len_seed.addWidget(self.length_spin, 1)
        len_seed.addWidget(QLabel("Seed:"))
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("random")
        self.seed_edit.setText("42")
        len_seed.addWidget(self.seed_edit, 1)
        run_layout.addLayout(len_seed)

        noise_row = QHBoxLayout()
        noise_row.addWidget(QLabel("ASR noise %:"))
        self.asr_noise_spin = QSpinBox()
        self.asr_noise_spin.setRange(0, 100)
        self.asr_noise_spin.setValue(15)
        self.asr_noise_spin.setSuffix("%")
        noise_row.addWidget(self.asr_noise_spin)
        noise_row.addStretch(1)
        self.preview_btn = QPushButton("Preview Sample")
        noise_row.addWidget(self.preview_btn)
        run_layout.addLayout(noise_row)

        run_layout.addWidget(QLabel("Output JSONL"))
        out_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("path to .jsonl")
        out_row.addWidget(self.output_edit, 1)
        self.browse_output_btn = QPushButton("Browse…")
        out_row.addWidget(self.browse_output_btn)
        run_layout.addLayout(out_row)

        self.generate_btn = QPushButton("Generate")
        self.cancel_btn = QPushButton("Cancel (best-effort)")
        self.cancel_btn.setEnabled(False)
        run_row = QHBoxLayout()
        run_row.addWidget(self.generate_btn, 1)
        run_row.addWidget(self.cancel_btn, 1)
        run_layout.addLayout(run_row)

        self.progress = QProgressBar()
        run_layout.addWidget(self.progress)

        run_layout.addWidget(QLabel("Log & Preview"))
        self.status_log = QTextEdit()
        self.status_log.setReadOnly(True)
        self.status_log.setMinimumHeight(210)
        run_layout.addWidget(self.status_log)

        sb.addWidget(run_box)

        cfg_box = QGroupBox("Config file")
        cfg_layout = QHBoxLayout(cfg_box)
        self.load_config_btn = QPushButton("Load config")
        self.save_config_btn = QPushButton("Save config")
        cfg_layout.addWidget(self.load_config_btn, 1)
        cfg_layout.addWidget(self.save_config_btn, 1)
        sb.addWidget(cfg_box)

        sb.addStretch(1)
        main_row.addWidget(sidebar, 0, Qt.AlignmentFlag.AlignTop)

        self.load_config_btn.clicked.connect(self._load_config_clicked)
        self.save_config_btn.clicked.connect(self._save_config_clicked)
        self.browse_output_btn.clicked.connect(self._browse_output_clicked)
        self.generate_btn.clicked.connect(self._generate_clicked)
        self.preview_btn.clicked.connect(self._preview_clicked)
        self.cancel_btn.clicked.connect(self._cancel_clicked)
        self.add_seq_weight_btn.clicked.connect(self.prompt_add_seq_label)
        self.add_bank_btn.clicked.connect(self.prompt_add_custom_ner_bank)
        self.del_bank_btn.clicked.connect(self._remove_selected_custom_bank)

        self.worker: GenerateWorker | None = None
        self._set_default_output()
        self._load_default_config()

    def _set_default_output(self) -> None:
        default_out = Path(__file__).resolve().parent / "output.jsonl"
        self.output_edit.setText(str(default_out))

    def _log(self, msg: str) -> None:
        self.status_log.append(msg)

    def _refresh_all_palettes(self) -> None:
        for tab in self.tabs.values():
            tab.refresh_label_palettes(self._seq_labels, self._custom_banks)

    def prompt_add_seq_label(self) -> None:
        text, ok = QInputDialog.getText(
            self,
            "Add Sequence Classification Label",
            "New sequence label name (e.g. COMMAND_TRANSFER):",
        )
        if not ok or not text.strip():
            return
        clean = text.strip().upper().replace(" ", "_")
        if clean not in self._seq_labels:
            self._seq_labels.append(clean)
            row = self.seq_weights_table.rowCount()
            self.seq_weights_table.insertRow(row)
            lbl_item = QTableWidgetItem(clean)
            lbl_item.setFlags(lbl_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.seq_weights_table.setItem(row, 0, lbl_item)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100.0)
            spin.setSingleStep(0.1)
            spin.setValue(1.0)
            self.seq_weights_table.setCellWidget(row, 1, spin)
            self._refresh_all_palettes()
            self._log(f"Added sequence label: {clean}")

    def prompt_add_custom_ner_bank(self) -> None:
        dlg = AddCustomNerBankDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        bank = dlg.get_bank()
        if bank is None:
            QMessageBox.warning(self, "Invalid Bank", "Provide both placeholder key and NER label.")
            return
        if bank.placeholder in BUILTIN_ENTITY_PLACEHOLDERS:
            QMessageBox.warning(
                self,
                "Reserved Placeholder",
                f"{{{bank.placeholder}}} is a built-in placeholder.",
            )
            return
        self._custom_banks[bank.placeholder] = bank
        self._populate_custom_banks_table()
        self._refresh_all_palettes()
        self._log(f"Added custom NER bank: {{{bank.placeholder}}} -> {bank.label}")

    def _remove_selected_custom_bank(self) -> None:
        row = self.custom_banks_table.currentRow()
        if row < 0:
            return
        item = self.custom_banks_table.item(row, 0)
        key = item.text().strip() if item else ""
        if key in self._custom_banks:
            del self._custom_banks[key]
        self.custom_banks_table.removeRow(row)
        self._refresh_all_palettes()

    def _populate_custom_banks_table(self) -> None:
        self.custom_banks_table.setRowCount(0)
        for key, bank in sorted(self._custom_banks.items()):
            row = self.custom_banks_table.rowCount()
            self.custom_banks_table.insertRow(row)
            k_item = QTableWidgetItem(key)
            k_item.setFlags(k_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.custom_banks_table.setItem(row, 0, k_item)
            self.custom_banks_table.setItem(row, 1, QTableWidgetItem(bank.label))
            self.custom_banks_table.setItem(row, 2, QTableWidgetItem("; ".join(bank.values)))

    def _read_custom_banks_from_table(self) -> dict[str, CustomBank]:
        banks: dict[str, CustomBank] = {}
        for r in range(self.custom_banks_table.rowCount()):
            k_item = self.custom_banks_table.item(r, 0)
            l_item = self.custom_banks_table.item(r, 1)
            v_item = self.custom_banks_table.item(r, 2)
            key = k_item.text().strip() if k_item else ""
            lbl = (l_item.text().strip() if l_item else key.upper()) or key.upper()
            raw_vals = v_item.text() if v_item else ""
            vals = [v.strip() for v in raw_vals.replace("\n", ";").split(";") if v.strip()]
            if key:
                banks[key] = CustomBank(placeholder=key, label=lbl, values=vals)
        return banks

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
        self._seq_labels = get_available_seq_labels(cfg)
        self._custom_banks = dict(cfg.custom_banks)

        self.locations_edit.setPlainText("\n".join(cfg.locations))
        self.addresses_edit.setPlainText("\n".join(cfg.addresses))
        self.statuses_edit.setPlainText("\n".join(cfg.statuses))
        self.noise_edit.setPlainText("\n".join(t.text for t in cfg.noise_templates))

        self.seq_weights_table.setRowCount(0)
        for lbl in self._seq_labels:
            row = self.seq_weights_table.rowCount()
            self.seq_weights_table.insertRow(row)
            lbl_item = QTableWidgetItem(lbl)
            lbl_item.setFlags(lbl_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.seq_weights_table.setItem(row, 0, lbl_item)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100.0)
            spin.setSingleStep(0.1)
            spin.setValue(float(cfg.seq_label_weights.get(lbl, 1.0)))
            self.seq_weights_table.setCellWidget(row, 1, spin)

        self._populate_custom_banks_table()
        self._refresh_all_palettes()

        for key, tab in self.tabs.items():
            g = cfg.prefix_groups.get(key)
            if g:
                tab.set_from_group_config(g)

    def _get_config_from_ui(self) -> DatasetConfig:
        self._custom_banks = self._read_custom_banks_from_table()

        seq_weights: dict[str, float] = {}
        seq_labels: list[str] = []
        for r in range(self.seq_weights_table.rowCount()):
            item = self.seq_weights_table.item(r, 0)
            lbl = item.text().strip() if item else ""
            if not lbl:
                continue
            seq_labels.append(lbl)
            spin = self.seq_weights_table.cellWidget(r, 1)
            seq_weights[lbl] = float(spin.value()) if isinstance(spin, QDoubleSpinBox) else 1.0

        noise_templates = [
            {"text": ln, "seq_label": "NOISE_OR_GARBLED", "ner_labeled": True}
            for ln in _split_lines(self.noise_edit.toPlainText())
        ]

        prefix_groups_dict: dict[str, Any] = {}
        for key, tab in self.tabs.items():
            g = tab.get_group_config_from_ui()
            prefix_groups_dict[key] = {
                "enabled": g.enabled,
                "key": g.key,
                "unit_count_min": g.unit_count_min,
                "unit_count_max": g.unit_count_max,
                "tail_pool": g.tail_pool,
                "templates": [
                    {"text": t.text, "seq_label": t.seq_label, "ner_labeled": t.ner_labeled}
                    for t in g.templates
                ],
                "event_types": g.event_types,
                "prefix_items": [
                    {"name": it.name, "prefix_base": it.prefix_base, "enabled": it.enabled}
                    for it in g.prefix_items
                ],
            }

        config_dict = {
            "metadata": {"version": 2},
            "seq_labels": seq_labels or list(self._seq_labels),
            "seq_label_weights": seq_weights,
            "locations": _split_lines(self.locations_edit.toPlainText()),
            "addresses": _split_lines(self.addresses_edit.toPlainText()),
            "statuses": _split_lines(self.statuses_edit.toPlainText()),
            "custom_banks": {
                k: {"label": b.label, "values": b.values}
                for k, b in self._custom_banks.items()
            },
            "noise_templates": noise_templates,
            "prefix_groups": prefix_groups_dict,
        }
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

    def _preview_clicked(self) -> None:
        try:
            cfg = self._get_config_from_ui()
            asr_prob = float(self.asr_noise_spin.value()) / 100.0
            rec = generate_single_sample(cfg, random.Random(), asr_noise_prob=asr_prob)
            spans = [
                f"{lbl}: {rec['text'][s:e]!r} [{s}:{e}]"
                for s, e, lbl in rec["labels"]
            ]
            self.status_log.append(
                f"\n[Preview] seq_label={rec['seq_label']} (ner_labeled={rec['ner_labeled']})\n"
                f"  text: {rec['text']}\n"
                f"  entities: {', '.join(spans) if spans else '(none)'}"
            )
        except Exception as e:
            QMessageBox.warning(self, "Preview error", str(e))

    def _generate_clicked(self) -> None:
        try:
            if self.worker and self.worker.isRunning():
                QMessageBox.information(self, "Working", "Generation is already running.")
                return

            cfg = self._get_config_from_ui()
            length = int(self.length_spin.value())
            seed_text = self.seed_edit.text().strip()
            seed = int(seed_text) if seed_text else None
            asr_prob = float(self.asr_noise_spin.value()) / 100.0

            output_path = Path(self.output_edit.text().strip())
            if not output_path.parent.exists():
                output_path.parent.mkdir(parents=True, exist_ok=True)

            self.progress.setValue(0)
            self.generate_btn.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self._log(f"Generating {length} records (ASR noise={int(asr_prob*100)}%)...")

            self.worker = GenerateWorker(
                cfg,
                length=length,
                seed=seed,
                output_path=output_path,
                asr_noise_prob=asr_prob,
            )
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
        QMessageBox.information(
            self,
            "Cancel",
            "Cancel is best-effort; wait for the current batch to finish.",
        )


def main() -> None:
    app = QApplication(sys.argv)
    apply_app_theme(app)
    win = MainWindow()
    win.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()

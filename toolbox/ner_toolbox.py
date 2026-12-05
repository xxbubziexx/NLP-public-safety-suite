"""
NLP Toolbox — single GUI for Doccano conversion, training conversion, train, API, and demo.
Uses tkinter (no extra deps). Run from project root: python toolbox/ner_toolbox.py
"""
import json
import subprocess
import sys
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

# Project root (parent of toolbox/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Conversion: raw / Doccano export / scanscribe .txt → Doccano import format
# ---------------------------------------------------------------------------

def _parse_scanscribe_line(line: str) -> tuple[str, str] | None:
    """Parse one line: [talkgroup] "transcript text". Returns (talkgroup, text) or None."""
    line = line.strip()
    if not line:
        return None
    idx = line.find("] ")
    if idx == -1:
        return None
    talkgroup = line[1:idx].strip()
    rest = line[idx + 2 :].strip()
    if rest.startswith('"') and rest.endswith('"'):
        text = rest[1:-1].replace('\\"', '"')
    else:
        text = rest
    return (talkgroup, text) if text else None


def convert_to_doccano(input_path: Path, output_path: Path, include_meta: bool) -> str:
    """Raw JSONL, Doccano export, or scanscribe .txt → Doccano import JSONL."""
    count = 0
    is_txt = input_path.suffix.lower() == ".txt"
    with open(input_path, encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        if is_txt:
            for line in f_in:
                parsed = _parse_scanscribe_line(line)
                if not parsed:
                    continue
                talkgroup, text = parsed
                out = {"text": text, "labels": []}
                if include_meta and talkgroup:
                    out["meta"] = {"talkgroup": talkgroup}
                f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
                count += 1
            return f"Wrote {count} lines to {output_path} (scanscribe .txt)"
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text", "")
            entities = rec.get("entities", [])
            if not entities and "labels" in rec:
                labels = rec["labels"]
            else:
                labels = [[e["start_offset"], e["end_offset"], e["label"]] for e in entities]
            out = {"text": text, "labels": labels}
            if include_meta:
                meta = {}
                if "id" in rec:
                    meta["id"] = rec["id"]
                for key in ("talkgroup", "timestamp", "score"):
                    val = (rec.get("metadata") or {}).get(key)
                    if val is not None:
                        meta[key] = val
                if meta:
                    out["meta"] = meta
            f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
            count += 1
    return f"Wrote {count} lines to {output_path}"


# ---------------------------------------------------------------------------
# Conversion: Doccano / raw (spans) → training JSONL (tokens + BIO labels)
# ---------------------------------------------------------------------------

def _spans_to_bio(text: str, spans: list[tuple[int, int, str]]) -> tuple[list[str], list[str]]:
    """Spans (start, end, label) → token list and BIO label list. Tokenize by whitespace.

    Uses **overlap** between char span and token span, not full containment. Strict
    containment breaks when tokens keep punctuation (e.g. ``3306,``) but annotations
    end before the comma, which wrongly leaves every unit but the last as ``O``.
    """
    tokens = text.split()
    if not tokens:
        return [], []
    start = 0
    token_spans: list[tuple[int, int]] = []
    for t in tokens:
        pos = text.find(t, start)
        if pos == -1:
            pos = start
        end = pos + len(t)
        token_spans.append((pos, end))
        start = end
    labels: list[str] = []
    for i, (t_start, t_end) in enumerate(token_spans):
        best_label: str | None = None
        best_overlap = 0
        best_span_len: int | None = None
        for s_start, s_end, label in spans:
            ol = min(t_end, s_end) - max(t_start, s_start)
            if ol <= 0:
                continue
            span_len = s_end - s_start
            if ol > best_overlap:
                best_overlap = ol
                best_label = label
                best_span_len = span_len
            elif ol == best_overlap and best_label is not None:
                # Tie: prefer the shorter span (more specific if nested).
                if best_span_len is not None and span_len < best_span_len:
                    best_label = label
                    best_span_len = span_len
        if best_label is None:
            labels.append("O")
        else:
            prev_same = i > 0 and (
                labels[-1] == f"I-{best_label}" or labels[-1] == f"B-{best_label}"
            )
            labels.append(f"I-{best_label}" if prev_same else f"B-{best_label}")
    return tokens, labels


def convert_to_training(input_path: Path, output_path: Path) -> str:
    """Doccano export or raw JSONL (text + entities/labels) → training JSONL (tokens, labels BIO)."""
    count = 0
    errs = []
    with open(input_path, encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errs.append(f"Line {i+1}: {e}")
                continue
            text = rec.get("text", "")
            spans = []
            if "entities" in rec:
                for e in rec["entities"]:
                    spans.append((e["start_offset"], e["end_offset"], e["label"]))
            elif "labels" in rec:
                for item in rec["labels"]:
                    if len(item) >= 3:
                        spans.append((int(item[0]), int(item[1]), item[2]))
            spans.sort(key=lambda x: (x[0], -x[1]))
            tokens, bio = _spans_to_bio(text, spans)
            if not tokens:
                continue
            f_out.write(json.dumps({"tokens": tokens, "labels": bio}, ensure_ascii=False) + "\n")
            count += 1
    msg = f"Wrote {count} lines to {output_path}"
    if errs:
        msg += "\nErrors: " + "; ".join(errs[:3])
    return msg


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def run_cmd(cmd: list, log_widget: scrolledtext.ScrolledText, cwd: Path | None = None):
    """Run command and stream stdout/stderr into log_widget."""
    log_widget.delete("1.0", tk.END)
    log_widget.insert(tk.END, f"Running: {' '.join(cmd)}\n\n")
    log_widget.update()
    try:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=cwd or Path.cwd(),
            bufsize=1,
        )
        for line in iter(p.stdout.readline, ""):
            log_widget.insert(tk.END, line)
            log_widget.see(tk.END)
            log_widget.update()
        p.wait()
        if p.returncode != 0:
            log_widget.insert(tk.END, f"\nExit code: {p.returncode}\n")
    except FileNotFoundError:
        log_widget.insert(tk.END, f"Command not found: {cmd[0]}\n")
    except Exception as e:
        log_widget.insert(tk.END, str(e) + "\n")


def main():
    root = tk.Tk()
    root.title("NLP Toolbox — Doccano, Train, API, Demo")
    root.minsize(520, 420)

    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    project_root = PROJECT_ROOT

    # ---- Tab 1: Convert to Doccano ----
    tab1 = ttk.Frame(notebook, padding=8)
    notebook.add(tab1, text="To Doccano")
    ttk.Label(tab1, text="Raw JSONL (text + entities) or scanscribe .txt ([talkgroup] \"text\") → Doccano import JSONL").pack(anchor=tk.W)
    f1 = ttk.Frame(tab1)
    f1.pack(fill=tk.X, pady=4)
    ent_raw = ttk.Entry(f1, width=50)
    ent_raw.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    ttk.Button(f1, text="Input…", command=lambda: ent_raw.delete(0, tk.END) or ent_raw.insert(0, filedialog.askopenfilename(filetypes=[("JSONL / TXT", "*.jsonl;*.txt"), ("JSONL", "*.jsonl"), ("Scanscribe TXT", "*.txt")]) or "")).pack(side=tk.LEFT)
    f2 = ttk.Frame(tab1)
    f2.pack(fill=tk.X, pady=4)
    ent_doc_out = ttk.Entry(f2, width=50)
    ent_doc_out.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    ttk.Button(f2, text="Output…", command=lambda: ent_doc_out.delete(0, tk.END) or ent_doc_out.insert(0, filedialog.asksaveasfilename(filetypes=[("JSONL", "*.jsonl")], defaultextension=".jsonl") or "")).pack(side=tk.LEFT)
    var_meta = tk.BooleanVar(value=True)
    ttk.Checkbutton(tab1, text="Include meta (id, talkgroup, timestamp, score)", variable=var_meta).pack(anchor=tk.W, pady=2)
    log1 = scrolledtext.ScrolledText(tab1, height=6, width=70)
    log1.pack(fill=tk.BOTH, expand=True, pady=4)
    def do_doccano():
        inp, out = ent_raw.get().strip(), ent_doc_out.get().strip()
        if not inp or not out:
            messagebox.showwarning("Missing paths", "Choose input and output files.")
            return
        try:
            msg = convert_to_doccano(Path(inp), Path(out), var_meta.get())
            log1.delete("1.0", tk.END)
            log1.insert(tk.END, msg)
        except Exception as e:
            log1.delete("1.0", tk.END)
            log1.insert(tk.END, str(e))
            messagebox.showerror("Error", str(e))
    ttk.Button(tab1, text="Convert", command=do_doccano).pack(anchor=tk.W)

    # ---- Tab 2: Convert to Training ----
    tab2 = ttk.Frame(notebook, padding=8)
    notebook.add(tab2, text="To Training")
    ttk.Label(tab2, text="Doccano export / raw JSONL → training JSONL (tokens + BIO labels)").pack(anchor=tk.W)
    f3 = ttk.Frame(tab2)
    f3.pack(fill=tk.X, pady=4)
    ent_train_in = ttk.Entry(f3, width=50)
    ent_train_in.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    ttk.Button(f3, text="Input…", command=lambda: ent_train_in.delete(0, tk.END) or ent_train_in.insert(0, filedialog.askopenfilename(filetypes=[("JSONL", "*.jsonl")]) or "")).pack(side=tk.LEFT)
    f4 = ttk.Frame(tab2)
    f4.pack(fill=tk.X, pady=4)
    ent_train_out = ttk.Entry(f4, width=50)
    ent_train_out.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
    ttk.Button(f4, text="Output…", command=lambda: ent_train_out.delete(0, tk.END) or ent_train_out.insert(0, filedialog.asksaveasfilename(filetypes=[("JSONL", "*.jsonl")], defaultextension=".jsonl") or "")).pack(side=tk.LEFT)
    log2 = scrolledtext.ScrolledText(tab2, height=6, width=70)
    log2.pack(fill=tk.BOTH, expand=True, pady=4)
    def do_training():
        inp, out = ent_train_in.get().strip(), ent_train_out.get().strip()
        if not inp or not out:
            messagebox.showwarning("Missing paths", "Choose input and output files.")
            return
        try:
            msg = convert_to_training(Path(inp), Path(out))
            log2.delete("1.0", tk.END)
            log2.insert(tk.END, msg)
        except Exception as e:
            log2.delete("1.0", tk.END)
            log2.insert(tk.END, str(e))
            messagebox.showerror("Error", str(e))
    ttk.Button(tab2, text="Convert", command=do_training).pack(anchor=tk.W)

    # ---- Tab 3: Train ----
    tab3 = ttk.Frame(notebook, padding=8)
    notebook.add(tab3, text="Train")
    ttk.Label(tab3, text="Train Multi-Task ModernBERT model (train_ner.py)").pack(anchor=tk.W)
    f5 = ttk.Frame(tab3)
    f5.pack(fill=tk.X, pady=2)
    ttk.Label(f5, text="Data:", width=8).pack(side=tk.LEFT)
    ent_data = ttk.Entry(f5, width=45)
    ent_data.insert(0, str(project_root / "dataset_generator" / "output.jsonl"))
    ent_data.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
    ttk.Button(f5, text="…", command=lambda: ent_data.delete(0, tk.END) or ent_data.insert(0, filedialog.askopenfilename(filetypes=[("JSONL", "*.jsonl")]) or ent_data.get())).pack(side=tk.LEFT)
    f6 = ttk.Frame(tab3)
    f6.pack(fill=tk.X, pady=2)
    ttk.Label(f6, text="Output:", width=8).pack(side=tk.LEFT)
    ent_out_model = ttk.Entry(f6, width=45)
    ent_out_model.insert(0, str(project_root / "models" / "incident_modernbert_multitask"))
    ent_out_model.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
    ttk.Button(f6, text="…", command=lambda: ent_out_model.delete(0, tk.END) or ent_out_model.insert(0, filedialog.askdirectory() or ent_out_model.get())).pack(side=tk.LEFT)
    f_base = ttk.Frame(tab3)
    f_base.pack(fill=tk.X, pady=2)
    ttk.Label(f_base, text="Base:", width=8).pack(side=tk.LEFT)
    ent_base_model = ttk.Entry(f_base, width=45)
    ent_base_model.insert(0, "answerdotai/ModernBERT-base")
    ent_base_model.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
    f7 = ttk.Frame(tab3)
    f7.pack(fill=tk.X, pady=2)
    ttk.Label(f7, text="Epochs:", width=8).pack(side=tk.LEFT)
    ent_epochs = ttk.Entry(f7, width=6)
    ent_epochs.insert(0, "5")
    ent_epochs.pack(side=tk.LEFT, padx=2)
    ttk.Label(f7, text="Max len:").pack(side=tk.LEFT, padx=(8, 2))
    ent_maxlen = ttk.Entry(f7, width=6)
    ent_maxlen.insert(0, "512")
    ent_maxlen.pack(side=tk.LEFT, padx=2)
    ttk.Label(f7, text="Precision:").pack(side=tk.LEFT, padx=(8, 2))
    var_precision = tk.StringVar(value="bf16")
    cmb_precision = ttk.Combobox(f7, textvariable=var_precision, values=["bf16", "fp16", "fp32"], state="readonly", width=6)
    cmb_precision.pack(side=tk.LEFT, padx=2)
    log3 = scrolledtext.ScrolledText(tab3, height=12, width=70)
    log3.pack(fill=tk.BOTH, expand=True, pady=4)
    def do_train():
        data = ent_data.get().strip()
        out = ent_out_model.get().strip()
        base_model = ent_base_model.get().strip() or "answerdotai/ModernBERT-base"
        if not data or not out:
            messagebox.showwarning("Missing paths", "Set data and output.")
            return
        try:
            epochs = int(ent_epochs.get().strip() or "5")
        except ValueError:
            epochs = 5
        try:
            max_len = int(ent_maxlen.get().strip() or "512")
        except ValueError:
            max_len = 512
        cmd = [
            sys.executable,
            str(project_root / "train_ner.py"),
            "--data", data,
            "--output", out,
            "--model-name", base_model,
            "--epochs", str(epochs),
            "--max-length", str(max_len),
        ]
        prec = var_precision.get()
        if prec == "bf16":
            cmd.append("--bf16")
        elif prec == "fp16":
            cmd.append("--fp16")
        run_cmd(cmd, log3, cwd=project_root)
    ttk.Button(tab3, text="Start training", command=do_train).pack(anchor=tk.W)

    # ---- Tab 4: Run API ----
    tab4 = ttk.Frame(notebook, padding=8)
    notebook.add(tab4, text="API")
    ttk.Label(tab4, text="Run NER + Sequence Classification API (Flask)").pack(anchor=tk.W)
    f8 = ttk.Frame(tab4)
    f8.pack(fill=tk.X, pady=4)
    ttk.Label(f8, text="Model:", width=8).pack(side=tk.LEFT)
    ent_model = ttk.Entry(f8, width=40)
    ent_model.insert(0, str(project_root / "models" / "incident_modernbert_multitask"))
    ent_model.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
    ttk.Button(f8, text="…", command=lambda: ent_model.delete(0, tk.END) or ent_model.insert(0, filedialog.askdirectory() or ent_model.get())).pack(side=tk.LEFT)
    f9 = ttk.Frame(tab4)
    f9.pack(fill=tk.X, pady=2)
    ttk.Label(f9, text="Port:", width=8).pack(side=tk.LEFT)
    ent_port = ttk.Entry(f9, width=8)
    ent_port.insert(0, "5000")
    ent_port.pack(side=tk.LEFT, padx=2)
    log4 = scrolledtext.ScrolledText(tab4, height=8, width=70)
    log4.pack(fill=tk.BOTH, expand=True, pady=4)
    api_proc = [None]
    def do_api():
        if api_proc[0] and api_proc[0].poll() is None:
            messagebox.showinfo("API", "API is already running.")
            return
        model = ent_model.get().strip()
        if not model or not Path(model).exists():
            messagebox.showerror("Error", f"Model path not found: {model}")
            return
        try:
            port = int(ent_port.get().strip() or "5000")
        except ValueError:
            port = 5000
        cmd = [
            sys.executable,
            str(project_root / "api.py"),
            "--model", model,
            "--port", str(port),
        ]
        log4.delete("1.0", tk.END)
        log4.insert(tk.END, f"Starting API: {' '.join(cmd)}\n")
        try:
            api_proc[0] = subprocess.Popen(
                cmd,
                cwd=project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            log4.insert(tk.END, f"API running at http://0.0.0.0:{port}\n")
        except Exception as e:
            log4.insert(tk.END, str(e))
    ttk.Button(tab4, text="Start API", command=do_api).pack(anchor=tk.W)

    # ---- Tab 5: Run Demo ----
    tab5 = ttk.Frame(notebook, padding=8)
    notebook.add(tab5, text="Demo")
    ttk.Label(tab5, text="Launch Streamlit NER demo in browser").pack(anchor=tk.W)
    log5 = scrolledtext.ScrolledText(tab5, height=6, width=70)
    log5.pack(fill=tk.BOTH, expand=True, pady=4)
    demo_proc = [None]
    def do_demo():
        if demo_proc[0] and demo_proc[0].poll() is None:
            messagebox.showinfo("Demo", "Demo is already running.")
            return
        cmd = [sys.executable, "-m", "streamlit", "run", str(project_root / "demo_app.py"), "--server.headless", "true"]
        log5.delete("1.0", tk.END)
        log5.insert(tk.END, "Starting Streamlit demo…\n")
        try:
            demo_proc[0] = subprocess.Popen(
                cmd,
                cwd=project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            log5.insert(tk.END, "Demo should open in browser (http://localhost:8501)\n")
        except Exception as e:
            log5.insert(tk.END, str(e))
    ttk.Button(tab5, text="Launch Demo", command=do_demo).pack(anchor=tk.W)

    root.mainloop()


if __name__ == "__main__":
    main()

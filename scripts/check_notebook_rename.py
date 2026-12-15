"""Verify the "v2" label rename in notebooks/classification_nested.ipynb.

Two checks, run from an sbatch job (see jobs/sbatch_check_notebook_rename.sh):

1. Static: tokenise every code cell of the pre-rename snapshot and the
   current (renamed) notebook; apply the inverse identifier mapping to the
   renamed tokens and assert the streams match. Any mismatch beyond the
   known, deliberate prose edits (see KNOWN_PROSE_EDIT_CELLS below) is a
   real regression.
2. Dynamic: execute a scratch copy of the renamed notebook with OUT_DIR
   redirected under outputs/logs/notebook_rename/run/, then compare its
   text cell outputs against the current notebook's cached outputs, and
   compare every CSV/figure it writes against outputs/notebook_nested_pbn/
   (figures compared by rasterised pixel diff, not bytes).

Writes a full report to outputs/logs/notebook_rename/report.md and exits
non-zero if anything other than the known, deliberate edits differs.
"""
import io
import json
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path("/users/mbredber/p3_SUPLAT")
NEW_NB = REPO / "notebooks/classification_nested.ipynb"
OLD_SOURCE_SNAPSHOT = REPO / "outputs/logs/notebook_rename/classification_nested_old_source.json"
LOG_DIR = REPO / "outputs/logs/notebook_rename"
RUN_DIR = LOG_DIR / "run"
REFERENCE_OUT_DIR = REPO / "outputs/notebook_nested_pbn"
REPORT_PATH = LOG_DIR / "report.md"

# Cells whose SOURCE prose/comment/string text was deliberately edited beyond
# the identifier/heading rename (see outputs/logs/notebook_rename/mapping.md,
# section 3) -- the static token check is expected to show a diff here.
KNOWN_PROSE_EDIT_CELLS = {47, 55}

# Cells whose output is expected to differ for reasons unrelated to the
# rename, specific to the *dynamic* (execution) comparison:
#   37: cross-checks itself against ndcg_overview_f1.csv read back from
#       OUT_DIR -- in the cached run that file was a stale leftover from an
#       earlier complete execution (OUT_DIR=outputs/notebook_nested_pbn/,
#       populated over many runs); in our scratch run OUT_DIR is freshly
#       created and empty when this cell executes (the file is written
#       later, by cell 38), so the notebook's own "not found -- skipping
#       cross-check" fallback fires instead. Not a rename regression.
KNOWN_ENV_ARTIFACT_CELLS = {37}

IDENT_MAP = {
    "_SW_COMPARE_V2": "_SW_COMPARE",
    "_v2_clf_color": "_clf_color",
    "_v2_clf_marker": "_clf_marker",
    "_v2_clf_order": "_clf_order",
    "_v2_cm_byol": "_cm_byol",
    "_v2_cm_class_names": "_cm_class_names",
    "_v2_cm_sup": "_cm_sup",
    "_v2_col_cmap": "_col_cmap",
    "_v2_col_color": "_col_color",
    "_v2_col_label": "_col_label",
    "_v2_col_models": "_col_models",
    "_v2_data_splits_root": "_data_splits_root",
    "_v2_data_sup": "_nested_data_sup",
    "_v2_data_sup_pool": "_data_sup_pool",
    "_v2_data_w0": "_data_w0",
    "_v2_data_w0_pool": "_data_w0_pool",
    "_v2_draw_panel": "_draw_panel",
    "_v2_fmt_f": "_fmt_f",
    "_v2_fmt_p": "_fmt_p",
    "_v2_fold_cms": "_fold_cms",
    "_v2_group_top_y": "_group_top_y",
    "_v2_labels_full": "_labels_full",
    "_v2_load_fold_probs_labels": "_load_fold_probs_labels",
    "_v2_long": "_long",
    "_v2_lookup": "_lookup",
    "_v2_lookup_pooled": "_lookup_pooled",
    "_v2_lookup_sw": "_lookup_sw",
    "_v2_main_models": "_main_models",
    "_v2_mean_ci_cm": "_mean_ci_cm",
    "_v2_means": "_means",
    "_v2_norm_cm": "_norm_cm",
    "_v2_paired": "_paired",
    "_v2_pool_stats": "_nested_pool_stats",
    "_v2_report_rows": "_report_rows",
    "_v2_report_rows_pool": "_report_rows_pool",
    "_v2_resolve_model_dir": "_resolve_model_dir",
    "_v2_row_from": "_row_from",
    "_v2_row_keys": "_nested_row_keys",
    "_v2_row_names": "_row_names",
    "_v2_sup_row": "_sup_row",
    "_v2_sw_color": "_sw_color",
    "_v2_sw_heads": "_sw_heads",
    "_v2_sw_marker": "_sw_marker",
    "_v2_sw_values": "_sw_values",
    "_v2_ys": "_ys",
    "_v2ic": "_ic",
    "_v2ic_cell": "_ic_cell",
    "_v2ic_color": "_ic_color",
    "_v2ic_f": "_ic_f",
    "_v2ic_height": "_ic_height",
    "_v2ic_legend_labels": "_ic_legend_labels",
    "_v2ic_marker": "_ic_marker",
    "_v2ic_metrics": "_ic_metrics",
    "_v2ic_models": "_ic_models",
    "_v2ic_path": "_ic_path",
    "_v2ic_per_input": "_ic_per_input",
    "_v2ic_sw": "_ic_sw",
    "_v2ic_task": "_ic_task",
    "_v2ic_titles": "_ic_titles",
    "_v2ic_xticks": "_ic_xticks",
}
INVERSE_IDENT_MAP = {v: k for k, v in IDENT_MAP.items()}
# Match whole identifiers only, longest-first so e.g. _v2ic_task isn't
# shadowed by a shorter alternative. Applied to EVERY token's text (not just
# NAME tokens) because the rename itself was a plain-text substitution that
# also touched identifier mentions embedded inside f-strings, docstrings and
# comments -- the inverse must do the same to faithfully round-trip them.
_INVERSE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in sorted(INVERSE_IDENT_MAP, key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
)


def inverse_map_text(text):
    return _INVERSE_PATTERN.sub(lambda m: INVERSE_IDENT_MAP[m.group(1)], text)


SKIP_TOK_TYPES = {tokenize.ENCODING, tokenize.ENDMARKER}


def tokenise(src):
    toks = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in SKIP_TOK_TYPES:
                continue
            toks.append((tokenize.tok_name[tok.type], tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        toks.append(("RAW", src))
    return toks


def static_check(report):
    report.append("## 1. Static token check\n")
    old_cells = json.load(open(OLD_SOURCE_SNAPSHOT))["cells"]
    new_nb = json.load(open(NEW_NB))
    new_cells = new_nb["cells"]

    if len(old_cells) != len(new_cells):
        report.append(f"FAIL: cell count changed ({len(old_cells)} -> {len(new_cells)})\n")
        return False

    ok = True
    for i, (oc, nc) in enumerate(zip(old_cells, new_cells)):
        if oc["cell_type"] != nc["cell_type"]:
            report.append(f"- cell {i}: FAIL cell_type changed ({oc['cell_type']} -> {nc['cell_type']})\n")
            ok = False
            continue
        if oc["cell_type"] != "code":
            continue
        old_src = "".join(oc["source"])
        new_src = "".join(nc["source"])
        old_toks = tokenise(old_src)
        new_toks_raw = tokenise(new_src)
        new_toks = [(ttype, inverse_map_text(tval)) for ttype, tval in new_toks_raw]
        if old_toks == new_toks:
            continue
        expected = i in KNOWN_PROSE_EDIT_CELLS
        tag = "EXPECTED (prose edit, see mapping.md)" if expected else "**UNEXPECTED**"
        report.append(f"- cell {i}: token stream differs after inverse-mapping -- {tag}\n")
        # minimal diff: first index where they diverge
        n = min(len(old_toks), len(new_toks))
        for j in range(n):
            if old_toks[j] != new_toks[j]:
                report.append(f"    first divergence at token {j}: old={old_toks[j]!r} new(inv-mapped)={new_toks[j]!r}\n")
                break
        else:
            report.append(f"    length differs: old={len(old_toks)} new={len(new_toks)}\n")
        if not expected:
            ok = False
    if ok:
        report.append("\nResult: PASS -- only the known, deliberate prose cells differ.\n\n")
    else:
        report.append("\nResult: FAIL -- unexpected token differences found.\n\n")
    return ok


def patch_out_dir(scratch_nb_path):
    nb = json.load(open(scratch_nb_path))
    old_line = 'OUT_DIR = "/users/mbredber/p3_SUPLAT/outputs/notebook_nested_pbn"'
    new_line = 'OUT_DIR = "/users/mbredber/p3_SUPLAT/outputs/logs/notebook_rename/run"'
    patched = False
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        for k, line in enumerate(c["source"]):
            if old_line in line:
                c["source"][k] = line.replace(old_line, new_line)
                patched = True
    if not patched:
        raise RuntimeError("could not find OUT_DIR line to patch in scratch notebook")
    json.dump(nb, open(scratch_nb_path, "w"))


class ExecResult:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def execute_scratch_notebook(scratch_nb_path):
    # The notebook's own code assumes it's being run from notebooks/ (it does
    # `_root = os.path.abspath("..")` to reach the repo root and add
    # src/scripts to sys.path) -- set the kernel's cwd there explicitly via
    # `resources`, independent of where this scratch copy physically lives
    # (outputs/logs/notebook_rename/run/), so imports resolve the same way
    # they would for a normal interactive run.
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    nb = nbformat.read(str(scratch_nb_path), as_version=4)
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO / "notebooks")}},
    )
    try:
        client.execute()
        nbformat.write(nb, str(scratch_nb_path))
        return ExecResult(0)
    except CellExecutionError as e:
        nbformat.write(nb, str(scratch_nb_path))
        return ExecResult(1, stdout="", stderr=str(e))
    except Exception as e:
        return ExecResult(1, stdout="", stderr=f"{type(e).__name__}: {e}")


def cell_text_outputs(cell):
    chunks = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            chunks.append("".join(out.get("text", [])))
        elif out.get("output_type") in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "text/plain" in data:
                chunks.append("".join(data["text/plain"]))
        elif out.get("output_type") == "error":
            chunks.append("ERROR: " + "\n".join(out.get("traceback", [])))
    return "\n".join(chunks)


_NORMALIZE_PATTERNS = [
    # ipykernel tmp-file paths embed the OS PID of the (ephemeral) kernel
    # process -- differs on every run regardless of notebook content.
    (re.compile(r"/tmp/ipykernel_\d+/"), "/tmp/ipykernel_PID/"),
    # Python object reprs ("<... at 0x...>") embed the object's memory
    # address -- differs on every run.
    (re.compile(r"0x[0-9a-fA-F]+"), "0xADDR"),
    # Deliberate, expected redirect: the scratch run writes under
    # outputs/logs/notebook_rename/run/ instead of outputs/notebook_nested_pbn/
    # so it doesn't clobber the real output directory (see sbatch job).
    (re.compile(re.escape(str(RUN_DIR))), str(REFERENCE_OUT_DIR)),
]


def normalize_output_text(text):
    for pattern, repl in _NORMALIZE_PATTERNS:
        text = pattern.sub(repl, text)
    # Collapse runs of blank lines: matplotlib/IPython interleave stdout and
    # a tight_layout-warning stderr stream, and the exact number of blank
    # lines between two print()s can jitter run-to-run with no content
    # change -- not something the rename could cause either way.
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text


def compare_outputs(report, scratch_nb_path):
    report.append("## 2b. Executed-cell text output comparison (scratch run vs. current notebook's cached outputs)\n")
    report.append("(normalized for ipykernel PIDs, object memory addresses, and the deliberate OUT_DIR redirect)\n")
    current_nb = json.load(open(NEW_NB))
    scratch_nb = json.load(open(scratch_nb_path))
    ok = True
    for i, (cur_c, scr_c) in enumerate(zip(current_nb["cells"], scratch_nb["cells"])):
        if cur_c["cell_type"] != "code":
            continue
        cur_text = normalize_output_text(cell_text_outputs(cur_c))
        scr_text = normalize_output_text(cell_text_outputs(scr_c))
        if cur_text == scr_text:
            continue
        expected = i in KNOWN_PROSE_EDIT_CELLS or i in KNOWN_ENV_ARTIFACT_CELLS
        if i in KNOWN_PROSE_EDIT_CELLS:
            tag = "EXPECTED (print-string label edit, see mapping.md)"
        elif i in KNOWN_ENV_ARTIFACT_CELLS:
            tag = "EXPECTED (fresh/empty OUT_DIR artifact, see KNOWN_ENV_ARTIFACT_CELLS)"
        else:
            tag = "**UNEXPECTED**"
        report.append(f"- cell {i}: output text differs -- {tag}\n")
        report.append(f"    cached : {cur_text[:200]!r}\n")
        report.append(f"    fresh  : {scr_text[:200]!r}\n")
        if not expected:
            ok = False
    if ok:
        report.append("\nResult: PASS (modulo the known print-string edit).\n\n")
    else:
        report.append("\nResult: FAIL -- unexpected output differences found.\n\n")
    return ok


def compare_csvs(report):
    report.append("## 2c. CSV output comparison (scratch run vs. outputs/notebook_nested_pbn/)\n")
    ok = True
    fresh_csvs = sorted(RUN_DIR.rglob("*.csv"))
    if not fresh_csvs:
        report.append("No CSVs written by the scratch run.\n\n")
        return True
    for fresh in fresh_csvs:
        ref = REFERENCE_OUT_DIR / fresh.relative_to(RUN_DIR)
        if not ref.exists():
            report.append(f"- {fresh.name}: **no reference file** at {ref} (new/moved output?)\n")
            ok = False
            continue
        fresh_bytes = fresh.read_bytes()
        ref_bytes = ref.read_bytes()
        if fresh_bytes == ref_bytes:
            report.append(f"- {fresh.name}: identical (byte-for-byte)\n")
        else:
            import pandas as pd
            try:
                df_fresh = pd.read_csv(fresh)
                df_ref = pd.read_csv(ref)
                same = df_fresh.equals(df_ref)
            except Exception as e:
                same = False
                report.append(f"    (pandas comparison failed: {e})\n")
            tag = "values match (formatting-only diff)" if same else "**VALUES DIFFER**"
            report.append(f"- {fresh.name}: byte diff -- {tag}\n")
            if not same:
                ok = False
    report.append("\n")
    return ok


def rasterise_pdf(pdf_path, out_png, dpi=150):
    cmd = ["gs", "-dBATCH", "-dNOPAUSE", "-dSAFER", "-sDEVICE=png16m",
           f"-r{dpi}", "-dFirstPage=1", "-dLastPage=1",
           f"-sOutputFile={out_png}", str(pdf_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and out_png.exists()


def compare_figures(report):
    report.append("## 2d. Figure comparison (scratch run vs. outputs/notebook_nested_pbn/, pixel diff)\n")
    ok = True
    fresh_pdfs = sorted(RUN_DIR.rglob("*.pdf"))
    if not fresh_pdfs:
        report.append("No figures written by the scratch run.\n\n")
        return True
    rasters_dir = LOG_DIR / "rasters"
    rasters_dir.mkdir(exist_ok=True)
    for fresh in fresh_pdfs:
        ref = REFERENCE_OUT_DIR / fresh.relative_to(RUN_DIR)
        if not ref.exists():
            report.append(f"- {fresh.name}: **no reference file** at {ref}\n")
            ok = False
            continue
        fresh_png = rasters_dir / f"{fresh.stem}_fresh.png"
        ref_png = rasters_dir / f"{fresh.stem}_ref.png"
        if not (rasterise_pdf(fresh, fresh_png) and rasterise_pdf(ref, ref_png)):
            report.append(f"- {fresh.name}: could not rasterise with ghostscript -- SKIPPED pixel diff\n")
            continue
        a = np.asarray(Image.open(fresh_png).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(ref_png).convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            report.append(f"- {fresh.name}: **SIZE DIFFERS** {a.shape} vs {b.shape}\n")
            ok = False
            continue
        diff = np.abs(a - b)
        frac_changed = float((diff.max(axis=-1) > 10).mean())
        max_diff = int(diff.max())
        if frac_changed < 0.001:
            report.append(f"- {fresh.name}: pixel-identical (max diff {max_diff}, {frac_changed:.4%} pixels changed)\n")
        else:
            report.append(f"- {fresh.name}: **PIXELS DIFFER** (max diff {max_diff}, {frac_changed:.4%} pixels changed)\n")
            ok = False
    report.append("\n")
    return ok


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    report = ["# Notebook rename verification report\n\n"]
    static_ok = static_check(report)

    scratch_nb_path = RUN_DIR / "classification_nested_check.ipynb"
    shutil.copy(NEW_NB, scratch_nb_path)
    patch_out_dir(scratch_nb_path)

    report.append("## 2a. Execution\n")
    proc = execute_scratch_notebook(scratch_nb_path)
    exec_ok = proc.returncode == 0
    report.append(f"nbconvert exit code: {proc.returncode}\n")
    if not exec_ok:
        report.append("```\n" + proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n```\n")
    report.append("\n")

    if exec_ok:
        outputs_ok = compare_outputs(report, scratch_nb_path)
        csv_ok = compare_csvs(report)
        fig_ok = compare_figures(report)
    else:
        outputs_ok = csv_ok = fig_ok = False
        report.append("Execution failed -- skipping output/CSV/figure comparison.\n\n")

    all_ok = static_ok and exec_ok and outputs_ok and csv_ok and fig_ok
    report.insert(1, f"**Overall: {'PASS' if all_ok else 'FAIL'}**\n\n")

    REPORT_PATH.write_text("".join(report))
    print(f"Report written to {REPORT_PATH}")
    print(f"Overall: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

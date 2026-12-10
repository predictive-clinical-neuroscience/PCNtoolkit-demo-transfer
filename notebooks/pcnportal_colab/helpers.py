"""Helpers for pcnportal_colab.ipynb: transfer a pretrained BLR model to your data.

The notebook only calls these functions, so users see no code. Steps:
download_model -> ask_for_csv (x2) -> prepare_data -> transfer -> save_results.
"""

from __future__ import annotations

import contextlib
import html
import io
import json
import os
import re
import shutil
import warnings
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import date
from importlib.metadata import version
from typing import Any, NoReturn
from unittest import mock

import numpy as np
import pandas as pd
import requests

SURFDRIVE = "https://surfdrive.surf.nl/public.php/webdav/models/"
SHARE_TOKEN = "NbqsLSa9zRrea7i"
SHARE_URL = "https://surfdrive.surf.nl/s/NbqsLSa9zRrea7i?dir=/models"
PAPER_TITLE = "Protocol Update: The Normative Modelling Paradigm for Computational Psychiatry"
PAPER_URL = "https://www.biorxiv.org/content/10.64898/2026.02.17.706268.full"
CITATION = f"de Boer et al. (2026). {PAPER_TITLE}. bioRxiv. https://doi.org/10.64898/2026.02.17.706268"

# Dropdown label -> model folder on SURFdrive. Only ROI models: voxel-wise ones do not fit in Colab.
MODELS = {
    "Cortical thickness, Destrieux atlas": "anat/thickness/meas-thickness_atlas-DES_alg-BLRw",
    "Surface area, Destrieux atlas": "anat/area/meas-area_atlas-DES_alg-BLRw",
    "Surface area, Desikan-Killiany atlas": "anat/area/meas-area_atlas-DK_alg-BLRw",
    "Subcortical volume, aseg": "anat/SCvolume/meas-SCvolume_atlas-aseg_alg-BLRw",
    "Fractional anisotropy (DWI), JHU atlas": "dwi/fa/meas-fa_atlas-JHU_alg-BLRw",
    "Functional connectivity (fMRI), Yeo 17 networks": "func/fc/meas-fc_atlas-Yeo17_alg-BLRw",
}
CENTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
N_GRID = 60
SUBJECT_ID_COLUMNS = ("sub_id", "subject_id", "participant_id", "subject", "id")
MIN_ADAPT_PER_SITE = 2  # BLR transfer needs a spread, so at least 2 people per site
FEW_ADAPT_PER_SITE = 10
HERE = os.path.dirname(os.path.abspath(__file__))


class DataProblem(Exception):
    """The data cannot be used. Each item of ``problems`` is a message for the user.

    Attributes
    ----------
    problems : list[str]
        Plain-language problems, each saying what to change.
    """

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


class _StopRun(Exception):
    """Stops "Run all" without a Python traceback."""

    def _render_traceback_(self) -> list[str]:
        # IPython shows this instead of the traceback
        return ["Stopped. Fix the points above, then choose Runtime > Run all again."]


@dataclass
class ModelInfo:
    """A downloaded pretrained model.

    Attributes
    ----------
    label : str
        Name shown in the dropdown.
    name : str
        BIDS-like model name, e.g. meas-thickness_atlas-DES_alg-BLRw.
    version : str
        Model version on SURFdrive.
    path : str
        Local folder that holds ``model/``.
    readme : str
        The model's README.md from SURFdrive.
    """

    label: str
    name: str
    version: str
    path: str
    readme: str = ""

    @property
    def meta(self) -> dict:
        with open(os.path.join(self.path, "model", "normative_model.json"), encoding="utf-8") as f:
            return json.load(f)

    @property
    def regions(self) -> list[str]:
        root = os.path.join(self.path, "model")
        return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


@dataclass
class Prepared:
    """Checked data, ready for transfer.

    Attributes
    ----------
    adapt, test : pandas.DataFrame
        Cleaned tables (sex as F/M, site as text, model column names).
    regions : list[str]
        Regions in both files and in the model.
    covariates, batch_effects : list[str]
        Taken from the model.
    notes : list[str]
        Things we fixed or that the user should know; they go in the dashboard.
    """

    adapt: pd.DataFrame
    test: pd.DataFrame
    regions: list[str]
    covariates: list[str]
    batch_effects: list[str]
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- display


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        return get_ipython() is not None
    except ImportError:
        return False


def say(text: str, ok: bool = True) -> None:
    """Show one short status line (a check mark or a warning sign in front)."""
    mark = "&#10003;" if ok else "&#9888;"
    color = "#0072B2" if ok else "#D55E00"
    if _in_notebook():
        from IPython.display import HTML, display

        display(HTML(f'<div style="font:15px sans-serif;margin:3px 0"><b style="color:{color}">{mark}</b> {text}</div>'))
    else:
        print(("OK  " if ok else "!!  ") + re.sub("<[^>]+>", "", text))


def show_problems(problems: list[str]) -> NoReturn:
    """Show what to fix in a box and stop "Run all"."""
    if _in_notebook():
        from IPython.display import HTML, display

        items = "".join(f"<li style='margin:4px 0'>{p}</li>" for p in problems)
        n = len(problems)
        display(HTML(
            "<div style='font:15px/1.45 sans-serif;background:#fff3d1;border:1.5px solid #E69F00;"
            "border-radius:8px;padding:12px 16px;max-width:820px;color:#222'>"
            f"<b>We could not run your data yet. Please change {'this' if n == 1 else f'these {n} things'} "
            "in your CSV file(s):</b>"
            f"<ol style='margin:8px 0 4px;padding-left:22px'>{items}</ol></div>"
        ))
        raise _StopRun()
    raise DataProblem(problems)


def quiet() -> None:
    """Hide PCNtoolkit's progress messages and Python warnings."""
    import pcntoolkit.util.output

    pcntoolkit.util.output.Output.set_show_messages(False)
    warnings.simplefilter("ignore")


# --------------------------------------------------------------------------- model


def _webdav_list(folder: str) -> list[str]:
    """Names inside a SURFdrive folder of the public share."""
    r = requests.request("PROPFIND", SURFDRIVE + folder + "/", auth=(SHARE_TOKEN, ""),
                         headers={"Depth": "1"}, timeout=60)
    r.raise_for_status()
    hrefs = [e.text for e in ET.fromstring(r.content).iter("{DAV:}href")]
    return [h.rstrip("/").split("/")[-1] for h in hrefs[1:]]


def download_model(label: str, dest: str = "models") -> ModelInfo:
    """Download the newest version of a pretrained model from SURFdrive.

    Parameters
    ----------
    label : str
        A key of ``MODELS``.
    dest : str
        Folder to download into.

    Returns
    -------
    ModelInfo
        Where the model is and what it is.
    """
    folder = MODELS[label]
    name = folder.split("/")[-1]
    versions = [v for v in _webdav_list(folder) if re.fullmatch(r"\d+(\.\d+)*", v)]
    newest = max(versions, key=lambda v: tuple(int(x) for x in v.split(".")))
    base = f"{SURFDRIVE}{folder}/{newest}/"
    path = os.path.join(dest, name)
    if not os.path.isdir(os.path.join(path, "model")):
        os.makedirs(dest, exist_ok=True)
        r = requests.get(base + name + ".zip", auth=(SHARE_TOKEN, ""), timeout=600)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(path)
    readme = requests.get(base + "README.md", auth=(SHARE_TOKEN, ""), timeout=60)
    info = ModelInfo(label, name, newest, path, readme.text if readme.ok else "")
    say(f"Model downloaded: <b>{html.escape(name)}</b> (version {newest}, {len(info.regions)} regions)")
    return info


# --------------------------------------------------------------------------- data in


def read_csv_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Read a CSV, also when Excel saved it with ; and decimal commas.

    Raises
    ------
    DataProblem
        If the file is not a readable CSV.
    """
    if filename.lower().endswith((".xlsx", ".xls")):
        raise DataProblem([f"<b>{html.escape(filename)}</b> is an Excel file. "
                           "In Excel choose File > Save As > CSV, and upload that file."])
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    first = text.splitlines()[0] if text else ""
    sep = max([",", ";", "\t"], key=first.count)
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    except Exception:
        raise DataProblem([f"<b>{html.escape(filename)}</b> could not be read as a CSV file."])
    df.columns = [str(c).strip() for c in df.columns]
    return df


def ask_for_csv(kind: str) -> tuple[pd.DataFrame, str]:
    """Open Colab's upload button and read the chosen CSV.

    Parameters
    ----------
    kind : str
        "adaptation" or "test"; only used in messages.

    Returns
    -------
    tuple[pandas.DataFrame, str]
        The table and its file name.
    """
    from google.colab import files
    from IPython.display import HTML, display

    display(HTML(f"<div style='font:16px sans-serif;margin:10px 0 4px'><b>Upload your {kind} file (.csv)</b></div>"))
    uploaded = files.upload()
    if not uploaded:
        show_problems([f"No {kind} file was uploaded."])
    filename, content = next(iter(uploaded.items()))
    try:
        df = read_csv_bytes(content, filename)
    except DataProblem as e:
        show_problems(e.problems)
    say(f"{kind.capitalize()} file read: {html.escape(filename)} ({len(df)} rows)")
    return df, filename


def _rows(idx: pd.Index | np.ndarray, limit: int = 5) -> str:
    """Spreadsheet row numbers (header is row 1)."""
    rows = [str(i + 2) for i in list(idx)[:limit]]
    more = f" and {len(idx) - limit} more" if len(idx) > limit else ""
    return ", ".join(rows) + more


def _names(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(f"<code>{html.escape(str(n))}</code>" for n in names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _to_sex(v: Any) -> str | None:
    s = str(v).strip().lower()
    if s in ("0", "0.0", "f", "female", "woman", "w"):
        return "F"
    if s in ("1", "1.0", "m", "male", "man"):
        return "M"
    return None


def prepare_data(adapt_df: pd.DataFrame, test_df: pd.DataFrame, info: ModelInfo,
                 names: tuple[str, str] = ("adaptation", "test")) -> Prepared:
    """Check the two files against the model and clean them.

    Fixes what is unambiguous (column-name case, sex coding, ; separators) and
    collects everything else as problems for the user.

    Parameters
    ----------
    adapt_df, test_df : pandas.DataFrame
        The uploaded tables.
    info : ModelInfo
        The downloaded model.
    names : tuple[str, str]
        File names, used in messages.

    Returns
    -------
    Prepared
        Cleaned data and notes for the dashboard.

    Raises
    ------
    DataProblem
        If anything blocks the transfer.
    """
    meta = info.meta
    covariates = list(meta["covariates"])
    batch_effects = list(meta["unique_batch_effects"])
    required = covariates + batch_effects
    model_regions = info.regions
    lower_regions = {r.lower(): r for r in model_regions}
    problems: list[str] = []
    notes: list[str] = []
    files = {"adaptation": adapt_df.copy(), "test": test_df.copy()}
    fname = dict(zip(files, names))

    for kind, df in files.items():
        f = f"Your {kind} file (<b>{html.escape(fname[kind])}</b>)"
        # Fix column names that only differ in upper/lower case
        renames = {}
        for c in df.columns:
            target = next((r for r in required if r.lower() == c.lower()), None) or lower_regions.get(c.lower())
            if target and target != c and target not in df.columns:
                renames[c] = target
        df.rename(columns=renames, inplace=True)

        missing = [c for c in required if c not in df.columns]
        if missing:
            problems.append(f"{f} has no column called {_names(missing)}. "
                            f"Every file needs the columns {_names(required)}.")

        for c in [c for c in batch_effects + covariates if c in df.columns]:
            empty = df.index[df[c].isna()]
            if len(empty):
                problems.append(f"{f}: <code>{c}</code> is empty in row(s) {_rows(empty)}.")
        for c in [c for c in covariates if c in df.columns]:
            num = pd.to_numeric(df[c], errors="coerce")
            bad = df.index[num.isna() & df[c].notna()]
            if len(bad):
                problems.append(f"{f}: <code>{c}</code> must be a number; row(s) {_rows(bad)} are not.")
            df[c] = num

        if "sex" in batch_effects and "sex" in df.columns:
            mapped = df["sex"].map(_to_sex)
            bad = sorted(set(df.loc[mapped.isna() & df["sex"].notna(), "sex"].astype(str)))
            if bad:
                problems.append(f"{f}: <code>sex</code> has value(s) {_names(bad)}. "
                                "Use 0 for female and 1 for male (or F and M).")
            df["sex"] = mapped
        for be in batch_effects:
            if be != "sex" and be in df.columns:
                df[be] = df[be].astype(str).str.strip()

        sid = next((c for c in df.columns if c.lower() in SUBJECT_ID_COLUMNS), None)
        if sid is None:
            df["sub_id"] = [f"row{i + 2}" for i in range(len(df))]
            notes.append(f"No subject ID column in the {kind} file, so people are named by their row number. "
                         "Add a column <code>sub_id</code> to keep your own IDs.")
        else:
            df["sub_id"] = df[sid].astype(str)
            dup = sorted(set(df.loc[df["sub_id"].duplicated(), "sub_id"]))
            if dup:
                notes.append(f"The {kind} file has repeated subject IDs: {_names(dup)}.")
        if renames:
            notes.append(f"In the {kind} file we renamed {_names(list(renames))} to match the model.")
        files[kind] = df

    adapt, test = files["adaptation"], files["test"]

    # Regions: in the model and in both files
    in_adapt = [r for r in model_regions if r in adapt.columns]
    in_test = [r for r in model_regions if r in test.columns]
    regions = [r for r in in_adapt if r in in_test]
    if not regions:
        problems.append(
            "None of your region columns have the names this model uses, "
            f"for example {_names(model_regions, 3)}. Did you pick the right model? "
            f"<details><summary>Show all {len(model_regions)} names</summary>"
            f"<code>{', '.join(html.escape(r) for r in model_regions)}</code></details>"
        )
    only_one = sorted(set(in_adapt) ^ set(in_test))
    if only_one:
        notes.append(f"{len(only_one)} region(s) are in only one of your files and were left out: {_names(only_one)}.")

    for kind, df in (("adaptation", adapt), ("test", test)):
        vals = df[regions].apply(pd.to_numeric, errors="coerce")
        text_cols = [r for r in regions if (vals[r].isna() & df[r].notna()).any()]
        if text_cols:
            problems.append(f"Your {kind} file has text where numbers should be, in {_names(text_cols)}.")
        empty_cols = [r for r in regions if df[r].isna().any()]
        if empty_cols:
            rows = df.index[df[empty_cols].isna().any(axis=1)]
            problems.append(f"Your {kind} file has empty cells in {_names(empty_cols)} "
                            f"(row(s) {_rows(rows)}). Fill them in or remove those rows.")
        df[regions] = vals

    # Sites: transfer learns each site from its adaptation people
    if "site" in batch_effects and "site" in adapt.columns and "site" in test.columns:
        n_site = adapt["site"].value_counts()
        for s, n in n_site[n_site < MIN_ADAPT_PER_SITE].items():
            problems.append(f"Site <code>{html.escape(s)}</code> has {n} person in the adaptation file; "
                            f"it needs at least {MIN_ADAPT_PER_SITE}.")
        for s in sorted(set(test["site"]) - set(adapt["site"])):
            problems.append(f"Site <code>{html.escape(s)}</code> is in the test file but not in the adaptation file. "
                            "Every test site needs healthy people in the adaptation file.")
        few = [f"{s} ({n})" for s, n in n_site.items() if MIN_ADAPT_PER_SITE <= n < FEW_ADAPT_PER_SITE]
        if few:
            notes.append(f"Few adaptation people at {', '.join(few)}. Transfer is more reliable with more.")
        known = sorted(set(adapt["site"]) & set(meta["unique_batch_effects"]["site"]))
        if known:
            notes.append(f"Site name(s) {_names(known)} also exist in the pretrained model. "
                         "They were still learned from your adaptation data only.")

    if problems:
        raise DataProblem(problems)

    for c in covariates:
        lo, hi = meta["covariate_ranges"][c]["min"], meta["covariate_ranges"][c]["max"]
        n_out = int(sum(((df[c] < lo) | (df[c] > hi)).sum() for df in (adapt, test)))
        if n_out:
            notes.append(f"{n_out} people have {c} outside the model's range ({lo:.0f} to {hi:.0f}); "
                         "their results are less reliable.")

    keep = ["sub_id"] + covariates + batch_effects + regions
    return Prepared(adapt[keep].reset_index(drop=True), test[keep].reset_index(drop=True),
                    regions, covariates, batch_effects, notes)


def check_data(adapt_df: pd.DataFrame, test_df: pd.DataFrame, info: ModelInfo,
               names: tuple[str, str] = ("adaptation", "test")) -> Prepared:
    """Run ``prepare_data``; in a notebook, show problems and stop on failure."""
    try:
        prep = prepare_data(adapt_df, test_df, info, names)
    except DataProblem as e:
        show_problems(e.problems)
    say(f"Data checked: {len(prep.adapt)} adaptation and {len(prep.test)} test people, "
        f"{len(prep.regions)} of {len(info.regions)} regions")
    for n in prep.notes:
        say(n, ok=False)
    return prep


# --------------------------------------------------------------------------- transfer


def _norm_data(df: pd.DataFrame, name: str, prep: Prepared):
    from pcntoolkit import NormData

    return NormData.from_dataframe(name, df, covariates=prep.covariates, batch_effects=prep.batch_effects,
                                   response_vars=prep.regions, subject_ids="sub_id")


def transfer(info: ModelInfo, prep: Prepared, out_dir: str = "results", png_plots: bool = False):
    """Transfer the model to the adaptation data and predict the test data.

    Sex keeps the pretrained estimates; every other batch effect (site) is
    learned from the adaptation data.

    Parameters
    ----------
    info : ModelInfo
        The pretrained model.
    prep : Prepared
        Checked data.
    out_dir : str
        Folder for the transferred model and results.
    png_plots : bool
        Also save PCNtoolkit's PNG centile and Q-Q plots (slow).

    Returns
    -------
    tuple
        Transferred NormativeModel, adaptation NormData, test NormData.
    """
    import pcntoolkit.normative_model as nm_module
    from pcntoolkit import NormativeModel
    from pcntoolkit.util.output import Output
    from progress import Bar

    quiet()
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    adapt, test = _norm_data(prep.adapt, "adapt", prep), _norm_data(prep.test, "test", prep)
    model = NormativeModel.load(info.path)
    reestimate = [be for be in prep.batch_effects if be != "sex"]

    # PCNtoolkit announces each region at each stage (about 9 per region); count those for the bar
    bar = Bar("Transferring the model")
    total, ticks = 9 * len(prep.regions) * (2 if png_plots else 1), 0

    def count(message: str, *args: Any, **kwargs: Any) -> None:
        nonlocal ticks
        if "model_name" in kwargs:
            ticks += 1
            frac = min(ticks / total, 0.99)
            bar.update(frac, bar.time_left(frac))

    patches = [mock.patch.object(Output, "print", count)]
    # transfer() always saves plots; skip them unless asked (150 regions take minutes)
    if not png_plots:
        patches += [mock.patch.object(nm_module, "plot_qq", lambda *a, **k: None),
                    mock.patch.object(nm_module, "plot_centiles", lambda *a, **k: None)]
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        new_model = model.transfer_predict(adapt, test, save_dir=out_dir, reestimate_batch_effects=reestimate)
    bar.finish()
    say(f"Transfer done for {len(prep.regions)} regions")
    return new_model, adapt, test


# --------------------------------------------------------------------------- results out


def _round(a: np.ndarray, digits: int) -> list:
    """Round to significant digits; NaN becomes None (JSON null)."""
    a = np.asarray(a, dtype=float).ravel()
    return [float(f"{v:.{digits}g}") if np.isfinite(v) else None for v in a]


def _centile_curves(model, prep: Prepared) -> dict:
    """Centile curves per site and sex, on an age grid around that site's people."""
    from pcntoolkit import NormData

    meta_rng = model.covariate_ranges[prep.covariates[0]]
    cov = prep.covariates[0]
    people = pd.concat([prep.adapt, prep.test])
    sexes = sorted(model.unique_batch_effects.get("sex", ["all"]))
    sites = sorted(people["site"].unique()) if "site" in prep.batch_effects else ["all"]
    parts, keys = [], []
    for site in sites:
        ages = people.loc[people["site"] == site, cov] if site != "all" else people[cov]
        pad = 0.03 * max(ages.max() - ages.min(), 1.0)
        lo, hi = max(ages.min() - pad, meta_rng["min"]), min(ages.max() + pad, meta_rng["max"])
        grid = np.linspace(lo, hi, N_GRID)
        for sex in sexes:
            g = pd.DataFrame({cov: grid})
            if "site" in prep.batch_effects:
                g["site"] = site
            if "sex" in prep.batch_effects:
                g["sex"] = sex
            for r in prep.regions:
                g[r] = 0.0  # placeholder, not used for centiles
            parts.append(g)
            keys.append((site, sex, grid))
    grid_df = pd.concat(parts, ignore_index=True)
    grid_df["sub_id"] = [f"g{i}" for i in range(len(grid_df))]
    grid_nd = NormData.from_dataframe("grid", grid_df, covariates=prep.covariates,
                                      batch_effects=prep.batch_effects, response_vars=prep.regions,
                                      subject_ids="sub_id")
    model.compute_centiles(grid_nd, centiles=CENTILES)
    cent = grid_nd.centiles.transpose("response_vars", "centile", "observations")
    cent = cent.sel(response_vars=prep.regions).values  # regions x centiles x points
    curves = {}
    for k, (site, sex, grid) in enumerate(keys):
        block = cent[:, :, k * N_GRID:(k + 1) * N_GRID]
        curves[f"{site}|{sex}"] = {"age": _round(grid, 4),
                                   "c": [[_round(block[r, c], 5) for c in range(len(CENTILES))]
                                         for r in range(len(prep.regions))]}
    return curves


def _readme_field(readme: str, key: str) -> str:
    m = re.search(rf"^\*\s*{key}[^:]*:\s*(.+)$", readme, flags=re.M | re.I)
    return m.group(1).strip() if m else ""


def dashboard_data(model, adapt, test, prep: Prepared, info: ModelInfo) -> dict:
    """Everything the dashboard draws, as plain JSON-able values."""
    people = pd.concat([prep.adapt.assign(set=0), prep.test.assign(set=1)], ignore_index=True)
    z = np.concatenate([adapt.Z.sel(response_vars=prep.regions).values,
                        test.Z.sel(response_vars=prep.regions).values])
    cov = prep.covariates[0]
    counts = (people.groupby(["site", "set", "sex"] if "sex" in people else ["site", "set"]).size()
              .rename("n").reset_index().to_dict("records"))
    return {
        "model": {
            "label": info.label, "name": info.name, "version": info.version,
            "training": _readme_field(info.readme, "Training set"),
            "ages": _readme_field(info.readme, "Age range"),
            "url": SHARE_URL,
        },
        "paper": {"title": PAPER_TITLE, "url": PAPER_URL},
        "date": date.today().isoformat(),
        "ptk": version("pcntoolkit"),
        "covariate": cov,
        "regions": prep.regions,
        "n_model_regions": len(info.regions),
        "sites": sorted(people["site"].unique()) if "site" in people else ["all"],
        "sexes": sorted(model.unique_batch_effects.get("sex", ["all"])),
        "curves": _centile_curves(model, prep),
        "people": {
            "id": people["sub_id"].tolist(),
            "set": people["set"].tolist(),
            "age": _round(people[cov].values, 4),
            "sex": people["sex"].tolist() if "sex" in people else ["all"] * len(people),
            "site": people["site"].tolist() if "site" in people else ["all"] * len(people),
            "y": [_round(people[r].values, 5) for r in prep.regions],
            "z": [_round(z[:, i], 3) for i in range(len(prep.regions))],
        },
        "counts": counts,
        "notes": prep.notes,
    }


def write_dashboard(data: dict, path: str) -> None:
    """Fill the dashboard template with the data and write one offline HTML file."""
    with open(os.path.join(HERE, "dashboard.html"), encoding="utf-8") as f:
        template = f.read()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    with open(path, "w", encoding="utf-8") as f:
        f.write(template.replace("__DASHBOARD_DATA__", payload))


README = """Normative model transfer results
================================

Pretrained model:    {name} (version {version})
Date:                {today}
PCNtoolkit version:  {ptk}
Adaptation people:   {n_adapt}
Test people:         {n_test}
Regions:             {n_regions}

dashboard.html            Open in a browser: centile plots per region.
results/Z_test.csv        Main result: one Z-score per person (row) and region (column).
results/                  All results for the test (_test) and adaptation (_adapt) people:
                          Z-scores, centiles and log-probabilities.
model/                    The transferred model.
plots/                    PNG centile and Q-Q plots (only if you ticked that box).

Sex kept the pretrained model's estimates; site was learned from your adaptation people.

Use the transferred model in Python (pip install pcntoolkit), from the unzipped folder:

    from pcntoolkit import NormativeModel
    model = NormativeModel.load(".")

Model information: {url}
Questions: https://neurostars.org/tag/pcntoolkit
PCNtoolkit docs: https://pcntoolkit.readthedocs.io/
Please cite: {citation}
"""


def save_results(model, adapt, test, prep: Prepared, info: ModelInfo, out_dir: str = "results",
                 zip_name: str | None = None) -> str:
    """Write the dashboard and README, zip everything and return the zip path."""
    # Model and date in the name, so runs with different models don't overwrite each other
    zip_name = zip_name or f"normative_results_{info.name}_{date.today().isoformat()}.zip"
    write_dashboard(dashboard_data(model, adapt, test, prep, info), os.path.join(out_dir, "dashboard.html"))
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(README.format(name=info.name, version=info.version, today=date.today().isoformat(),
                              ptk=version("pcntoolkit"), n_adapt=len(prep.adapt), n_test=len(prep.test),
                              n_regions=len(prep.regions), url=SHARE_URL, citation=CITATION))
    with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, names in os.walk(out_dir):
            for n in sorted(names):
                # Skip PCNtoolkit's file locks; fit statistics are left out for now
                if n.endswith(".lock") or n.startswith("statistics_"):
                    continue
                p = os.path.join(root, n)
                zf.write(p, os.path.relpath(p, out_dir))
    say(f"Results packed: {zip_name} ({os.path.getsize(zip_name) / 1e6:.1f} MB)")
    return zip_name


def show_dashboard(path: str, height: int = 980) -> None:
    """Show the dashboard inside the notebook output."""
    from IPython.display import HTML, display

    with open(path, encoding="utf-8") as f:
        page = f.read()
    display(HTML(f'<iframe srcdoc="{html.escape(page, quote=True)}" '
                 f'style="width:100%;height:{height}px;border:0"></iframe>'))


def offer_download(zip_path: str) -> None:
    """Ask the browser to download the zip, and say where it usually ends up.

    The browser, not Colab, decides whether a "Save as" window opens.
    """
    from google.colab import files
    from IPython.display import HTML, display

    files.download(zip_path)
    name = html.escape(zip_path)
    display(HTML(
        "<div style='font:15px/1.5 sans-serif;background:#fff3d1;border:1.5px solid #E69F00;"
        "border-radius:8px;padding:12px 16px;max-width:820px;color:#222;margin:8px 0'>"
        f"<b>Your results are downloading:</b> <code>{name}</code><br>"
        "Find it in your <b>Downloads</b> folder (Windows, Mac and Linux), "
        "or click the download icon at the top right of your browser.<br>"
        "<span style='color:#5a5a5a'>Want to choose the folder yourself? "
        "Turn on <i>Ask where to save each file</i> in your browser's download settings and run this cell again.<br>"
        "No download? Click the folder icon on the left of this page, then the three dots next to "
        f"<code>{name}</code> &gt; Download.</span></div>"
    ))

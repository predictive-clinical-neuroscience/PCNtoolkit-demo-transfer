"""Helpers for pcnportal_colab.ipynb: transfer a pretrained BLR model to your data.

The notebook only calls these functions, so users see no code. Steps:
download_model -> ask_for_csv (x2) -> prepare_data -> transfer -> save_results.
"""

from __future__ import annotations

import contextlib
import functools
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
# Example data: 85 ICBM people (FCON 1000), with Destrieux thickness and aseg volumes only
EXAMPLE_MODELS = ("Cortical thickness, Destrieux atlas", "Subcortical volume, aseg")
EXAMPLE_FILES = ("icbm_adaptation.csv", "icbm_test.csv")
EXAMPLE_NOTE = "This is example data (85 people from ICBM, FCON 1000), not your own data."
CENTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
N_GRID = 60
SUBJECT_ID_COLUMNS = ("sub_id", "subject_id", "participant_id", "subject", "id")
MIN_ADAPT_PER_SITE = 2  # BLR transfer needs a spread, so at least 2 people per site
FEW_ADAPT_PER_SITE = 10
UNIT_RATIO = 10  # a region median this many times off the training mean (and > 5 SD away) means wrong units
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

    @functools.cached_property
    def _region_info(self) -> dict[str, dict]:
        """Region -> {"fitted": bool, "mean": float, "sd": float} (mean/sd of the training data)."""
        root = os.path.join(self.path, "model")
        out = {}
        for d in sorted(os.listdir(root)):
            f = os.path.join(root, d, "regression_model.json")
            if os.path.isfile(f):
                with open(f, encoding="utf-8") as fh:
                    j = json.load(fh)
                scaler = j.get("outscaler") or {}
                out[d] = {"fitted": j.get("model", {}).get("is_fitted", True),
                          "mean": scaler.get("m"), "sd": scaler.get("s")}
        return out

    @property
    def regions(self) -> list[str]:
        """Regions the model can transfer."""
        return [r for r, i in self._region_info.items() if i["fitted"]]

    @property
    def unfitted(self) -> list[str]:
        """Regions in the model folder whose pretrained fit failed; they cannot be used."""
        return [r for r, i in self._region_info.items() if not i["fitted"]]

    def training_scale(self, region: str) -> tuple[float | None, float | None]:
        """Mean and SD of a region in the training data, in the model's units."""
        i = self._region_info.get(region, {})
        return i.get("mean"), i.get("sd")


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
    recipe : dict
        How each file was read and cleaned, per file kind; used to write reproduce.py.
    """

    adapt: pd.DataFrame
    test: pd.DataFrame
    regions: list[str]
    covariates: list[str]
    batch_effects: list[str]
    notes: list[str] = field(default_factory=list)
    recipe: dict = field(default_factory=dict)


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
    encoding = "utf-8-sig"
    try:
        text = content.decode(encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        text = content.decode(encoding)
    first = text.splitlines()[0] if text else ""
    sep = max([",", ";", "\t"], key=first.count)
    decimal = "," if sep == ";" else "."
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    except Exception:
        raise DataProblem([f"<b>{html.escape(filename)}</b> could not be read as a CSV file."])
    df.columns = [str(c).strip() for c in df.columns]
    # remembered for reproduce.py
    df.attrs["csv"] = {"path": filename, "sep": sep, "decimal": decimal, "encoding": encoding}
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


def example_model(label: str) -> str:
    """The model to use with the example data: ``label`` if the data fits it, else Destrieux thickness."""
    if label in EXAMPLE_MODELS:
        return label
    say(f"The example data has no {html.escape(label.split(',')[0].lower())}, "
        f"so we use the <b>{EXAMPLE_MODELS[0]}</b> model.", ok=False)
    return EXAMPLE_MODELS[0]


def example_data(code_url: str) -> tuple[tuple[pd.DataFrame, str], tuple[pd.DataFrame, str]]:
    """Download the example adaptation and test files from the GitHub repository.

    Parameters
    ----------
    code_url : str
        Raw GitHub URL of this folder (``RAW`` in the notebook); the data sit in
        ``data/pcnportal/`` of the same branch.

    Returns
    -------
    tuple
        ``(adaptation table, file name), (test table, file name)``.
    """
    base = code_url.split("notebooks/")[0] + "data/pcnportal/"
    out = []
    for name in EXAMPLE_FILES:
        r = requests.get(base + name, timeout=60)
        r.raise_for_status()
        df = read_csv_bytes(r.content, name)
        df.attrs["csv"]["path"] = base + name  # reproduce.py can read it straight from GitHub
        out.append((df, name))
    say(f"Example data loaded: {len(out[0][0])} adaptation and {len(out[1][0])} test people from ICBM")
    return out[0], out[1]


def _rows(idx: pd.Index | np.ndarray, limit: int = 5) -> str:
    """Spreadsheet row numbers (header is row 1)."""
    rows = [str(i + 2) for i in list(idx)[:limit]]
    more = f" and {len(idx) - limit} more" if len(idx) > limit else ""
    return ", ".join(rows) + more


def _names(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(f"<code>{html.escape(str(n))}</code>" for n in names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _num(x: float) -> str:
    """A readable number: 1,550 or 2.91 or 0.454."""
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3g}"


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
    recipe = {kind: dict(src.attrs.get("csv") or {"path": fname[kind], "sep": ",", "decimal": ".",
                                                   "encoding": "utf-8-sig"})
              for kind, src in (("adaptation", adapt_df), ("test", test_df))}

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
        recipe[kind].update(renames=renames, id_column=sid)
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
    no_fit = [r for r in info.unfitted if r in adapt.columns or r in test.columns]
    if no_fit:
        notes.append(f"The pretrained model has no fit for {_names(no_fit)}, so we left it out.")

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

    # Units: each region's median should be near the model's training data, not 10x or 1000x off
    for kind, df in (("adaptation", adapt), ("test", test)):
        off = []
        for r in regions:
            mean, sd = info.training_scale(r)
            med = df[r].median()
            if mean and sd and mean > 0 and med > 0:
                ratio = med / mean
                if (ratio > UNIT_RATIO or ratio < 1 / UNIT_RATIO) and abs(med - mean) > 5 * sd:
                    off.append((r, med, mean))
        if off:
            r0, med0, mean0 = off[0]
            factor = 10 ** round(abs(np.median([np.log10(m / mu) for _, m, mu in off])))
            way = "smaller" if med0 < mean0 else "larger"
            hints = {"smaller": {1000: "cm³ instead of mm³", 100: "cm² instead of mm²", 10: "cm instead of mm"},
                     "larger": {100: "% instead of a 0–1 scale"}}
            hint = hints[way].get(factor)
            hint = f" (for example {hint})" if hint else ""
            problems.append(
                f"In your {kind} file, {len(off)} region(s) have values about {factor:,}× {way} than the model "
                f"expects: {_names([r for r, _, _ in off])}. For example <code>{html.escape(r0)}</code>: your median "
                f"is {_num(med0)}, the model's training data average {_num(mean0)}. Please check the units{hint}.")

    # Same person in both files: the model learned from them, so their test Z-scores look too good
    if recipe["adaptation"]["id_column"] and recipe["test"]["id_column"]:
        both = sorted(set(adapt["sub_id"]) & set(test["sub_id"]))
        if both:
            notes.append(f"{len(both)} people are in both files: {_names(both)}. The model learned from them, "
                         "so their test Z-scores are too close to 0. Usually the test file has only other people.")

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
                    regions, covariates, batch_effects, notes, recipe)


def check_data(adapt_df: pd.DataFrame, test_df: pd.DataFrame, info: ModelInfo,
               names: tuple[str, str] = ("adaptation", "test"), example: bool = False) -> Prepared:
    """Run ``prepare_data``; in a notebook, show problems and stop on failure.

    With ``example=True`` the dashboard says that this is example data.
    """
    try:
        prep = prepare_data(adapt_df, test_df, info, names)
    except DataProblem as e:
        show_problems(e.problems)
    say(f"Data checked: {len(prep.adapt)} adaptation and {len(prep.test)} test people, "
        f"{len(prep.regions)} of {len(info.regions)} regions")
    for n in prep.notes:
        say(n, ok=False)
    if example:
        prep.notes.insert(0, EXAMPLE_NOTE)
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
    prep.recipe.update(png_plots=png_plots, reestimate=reestimate)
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
reproduce.py              Runs the same analysis again with PCNtoolkit, without Colab.
                          Share it with your paper so others can repeat it.

Sex kept the pretrained model's estimates; site was learned from your adaptation people.

Use the transferred model in Python (pip install pcntoolkit), from the unzipped folder:

    from pcntoolkit import NormativeModel
    model = NormativeModel.load(".")

Model information: {url}
Questions: https://neurostars.org/tag/pcntoolkit
PCNtoolkit docs: https://pcntoolkit.readthedocs.io/
Please cite: {citation}
"""


REPRODUCE = '''"""Repeat the normative model transfer made with PCNportal on Colab ($today).

Pretrained model:  $name, version $version
PCNtoolkit:        $ptk
Adaptation file:   $adapt_path ($n_adapt people)
Test file:         $test_path ($n_test people)

Install:  pip install "$pip_spec" requests
Run:      python reproduce.py   (with the two CSV files next to this script)
Result:   reproduced/results/Z_test.csv, the same Z-scores as results/Z_test.csv
"""

import io
import zipfile

import pandas as pd
import requests

import pcntoolkit.normative_model as nm
from pcntoolkit import NormativeModel, NormData

# 1. Download the pretrained model (this exact version) from the Normative Model Hub
MODEL_URL = "$model_url"
r = requests.get(MODEL_URL, auth=("$token", ""), timeout=600)
r.raise_for_status()
zipfile.ZipFile(io.BytesIO(r.content)).extractall("pretrained")
model = NormativeModel.load("pretrained")

# 2. Read and clean the data, the same way PCNportal did
COVARIATES = $covariates
BATCH_EFFECTS = $batch_effects
REGIONS = $regions  # $n_regions regions in the model and in both files
SEX = {"0": "F", "0.0": "F", "f": "F", "female": "F", "woman": "F", "w": "F",
       "1": "M", "1.0": "M", "m": "M", "male": "M", "man": "M"}


def load(path, sep, decimal, encoding, renames, id_column):
    df = pd.read_csv(path, sep=sep, decimal=decimal, encoding=encoding)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=renames)  # match the model's column names
    df["sub_id"] = df[id_column].astype(str) if id_column else [f"row{i + 2}" for i in range(len(df))]
    df[COVARIATES + REGIONS] = df[COVARIATES + REGIONS].apply(pd.to_numeric)
    for be in BATCH_EFFECTS:
        df[be] = df[be].astype(str).str.strip()
    if "sex" in BATCH_EFFECTS:
        df["sex"] = df["sex"].str.lower().map(SEX)  # 0/1 -> F/M, as in the model
    return df[["sub_id"] + COVARIATES + BATCH_EFFECTS + REGIONS]


def norm_data(name, df):
    return NormData.from_dataframe(name, df, covariates=COVARIATES, batch_effects=BATCH_EFFECTS,
                                   response_vars=REGIONS, subject_ids="sub_id")


adapt = load($adapt_args)
test = load($test_args)

# 3. Transfer: $reestimate_text
$plots_lines
new_model = model.transfer_predict(norm_data("adapt", adapt), norm_data("test", test),
                                   save_dir="reproduced", reestimate_batch_effects=$reestimate)

# 4. Z-scores
print("Done. Z-scores: reproduced/results/Z_test.csv")
'''


def _ptk_pip_spec() -> tuple[str, str]:
    """The installed PCNtoolkit as (readable text, pip requirement), with the git commit if any."""
    from importlib.metadata import distribution

    v = version("pcntoolkit")
    try:
        url = json.loads(distribution("pcntoolkit").read_text("direct_url.json") or "{}")
        commit = url["vcs_info"]["commit_id"]
        return f"{v} (commit {commit[:8]})", f"pcntoolkit @ git+{url['url']}@{commit}"
    except (KeyError, TypeError, ValueError):
        return v, f"pcntoolkit=={v}"


def write_reproduce(prep: Prepared, info: ModelInfo, path: str) -> None:
    """Write a standalone PCNtoolkit script that repeats this transfer."""
    from pprint import pformat
    from string import Template

    def args(kind: str) -> str:
        r = prep.recipe[kind]
        return (",\n" + " " * 4).join([""] + [f"{k}={r[k]!r}" for k in
                                               ("path", "sep", "decimal", "encoding", "id_column", "renames")])[1:] + ",\n"

    def short(kind: str) -> str:
        p = prep.recipe[kind]["path"]
        return p.rsplit("/", 1)[-1]

    reest = prep.recipe.get("reestimate", [be for be in prep.batch_effects if be != "sex"])
    kept = [be for be in prep.batch_effects if be not in reest]
    text = " and ".join(reest) + " learned from the adaptation people" if reest else "nothing re-estimated"
    if kept:
        text += "; " + " and ".join(kept) + (" keeps" if len(kept) == 1 else " keep") + " the pretrained estimates"
    plots = ("" if prep.recipe.get("png_plots") else
             "# Skip the PNG plots (slow); delete the next line to get them\n"
             "nm.plot_qq = nm.plot_centiles = lambda *a, **k: None")
    ptk, pip_spec = _ptk_pip_spec()
    script = Template(REPRODUCE).substitute(
        today=date.today().isoformat(), name=info.name, version=info.version, ptk=ptk, pip_spec=pip_spec,
        adapt_path=short("adaptation"), test_path=short("test"), n_adapt=len(prep.adapt), n_test=len(prep.test),
        model_url=f"{SURFDRIVE}{MODELS[info.label]}/{info.version}/{info.name}.zip", token=SHARE_TOKEN,
        covariates=repr(prep.covariates), batch_effects=repr(prep.batch_effects),
        regions=pformat(prep.regions, width=100, compact=True).replace("\n", "\n" + " " * 10),
        n_regions=len(prep.regions), adapt_args=args("adaptation"), test_args=args("test"),
        reestimate_text=text, plots_lines=plots, reestimate=repr(reest),
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(script)


def save_results(model, adapt, test, prep: Prepared, info: ModelInfo, out_dir: str = "results",
                 zip_name: str | None = None) -> str:
    """Write the dashboard, README and reproduce.py, zip everything and return the zip path."""
    # Measure and date in the name, e.g. normative_results_thickness_2026-12-10.zip
    measure = re.search(r"meas-([A-Za-z0-9]+)", info.name)
    zip_name = zip_name or f"normative_results_{measure.group(1) if measure else 'model'}_{date.today().isoformat()}.zip"
    write_dashboard(dashboard_data(model, adapt, test, prep, info), os.path.join(out_dir, "dashboard.html"))
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(README.format(name=info.name, version=info.version, today=date.today().isoformat(),
                              ptk=version("pcntoolkit"), n_adapt=len(prep.adapt), n_test=len(prep.test),
                              n_regions=len(prep.regions), url=SHARE_URL, citation=CITATION))
    write_reproduce(prep, info, os.path.join(out_dir, "reproduce.py"))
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

    files.download(zip_path)
    say(f"Your results ({html.escape(zip_path)}) are downloaded automatically to your computer.<br>"
        "No download? Click the folder icon on the left sidebar of Google Colab and download it from there.")

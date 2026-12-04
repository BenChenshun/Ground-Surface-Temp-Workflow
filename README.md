# Pavement Tools for Grasshopper

Pavement Tools adds weather-driven penetration-depth screening and a CondFD pavement/soil workflow to Rhino 8 Grasshopper. It uses a dedicated outdoor roof as a one-dimensional pavement and soil column.

[Download the Windows Yak installer](pavement-tools-0.2.1-any-win.yak)

## Installation

1. Install Rhino 8, Ladybug Tools, and EnergyPlus 24.2.0. Ladybug and Honeybee provide the weather, calendar, and construction inputs.
2. Install NumPy in a standalone Python environment. Ground Run and Penetration Depth look for a package-local backend virtual environment, then a local Python installation. Keep `repo_path` empty to use the installed package backend, or point it to a source checkout's `backend` folder.
3. Install the local Yak release with `yak install <path-to-package.yak>` and restart Rhino. The five components appear under **Pavement Tools**.

## Wiring

- Connect **LB Download Weather** `epw_file` and **LB Analysis Period** `period` to **Ground Settings**. Select whole days within one nonleap year.
- Feed **HB Opaque Construction** to **Construction to JSON**, then its output to Ground Settings `pavement_construction_json`. Layer the solid materials exterior to interior. Soil depth is a separate input.
- Connect Ground Settings `request_json` to **Penetration Depth** and **Ground Run**. Screening uses the selected dates unless the full-year toggle is enabled.
- Configure the bottom with `kusuda_achenbach`, `constant_temperature`, or `scheduled_temperature`. The scheduled mode expects 8,760 hourly `temperature_C` values starting January 1 at the modeled depth.
- For an automatic KA estimate, connect the EPW path and total pavement-plus-soil depth in meters to **KA Bottom Temperature**. Connect its `ka_json` to **Ground Settings** in KA mode. The fit uses the full annual cycle. An optional whole-day LB Analysis Period limits the hourly preview.
- Provide an output folder and connect a Grasshopper Button to Ground Run `execute`. Set `run_simulation` false for a build-only check, then enable it to run the boundary audit.

The bundled example is synthetic. Set its `source_model` to the absolute path of `examples/synthetic_source.epJSON` and select a local EPW or wire LB Download Weather. Set the request's `energyplus` to the 24.2 executable if it is unavailable on PATH. The example bottom inputs demonstrate syntax. The periodic screen gives a convergence-study candidate, and EnergyPlus audits numerical enforcement.

**KA Bottom Temperature** fits the EPW's monthly ground records, when available. With no usable ground records it fits an annual harmonic to dry-bulb air temperatures as a surface proxy. The summary identifies the data source and whether diffusivity was fitted, supplied, or assumed. A weather-derived estimate requires site measurements for calibration. This component runs in Rhino's Python 3 runtime without a separate Python executable.

Source for the Grasshopper scripts and backend is in `backend/grasshopper`. The release does not redistribute Ladybug or Honeybee components, EnergyPlus, external EPWs, or the private research repository.

Ground Run accepts an optional list of exported roof identifiers at `target_surfaces`. Use one dedicated, load-free ground Room with one horizontal roof per patch in the same export. The selected patches share construction and bottom settings. Multi-patch simulations write hourly outside-face temperatures for the whole model into one SQL and audit each target.

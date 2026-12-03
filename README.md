# VP0015 — Data and code

Raw data, processed tables and analysis/simulation code for:

**F. Gül, "Thickness-dependent reversal of the oxygen-deficient interlayer effect on the initial switching of ZnO memristors"** (submitted to *Nanoscale*, 2026).

| Folder | Contents |
|---|---|
| `raw/` | Original current–voltage–time files (Keithley 2400 source-meter, recorded 2014) of samples SPT445, SPT444, SPT441, SPT439 |
| `raw/setup/` | Set-up file of each measurement (voltage limits, step, number of loops, current limit — stored value is in A, time stamp) |
| `processed/` | Per-file and per-loop tables, pristine I–V medians, statistics and model summaries (CSV/JSON) |
| `code/` | Python parsing, statistics, plotting and model-driver scripts; `code/run_all.sh` regenerates every number and figure |
| `sim/` | FreeFEM 4.15 scripts: `forming2.edp` (electro-thermal–ionic model), `verify_coax*.edp` (verification), `getARGV.idp` |

Device structures: SPT445 Al/ZnO/Al 30 nm; SPT444 Al/ZnO/ZnO<sub>1−x</sub>/ZnO/Al 30 nm; SPT441 Al/ZnO/Al 300 nm; SPT439 Al/ZnO/ZnO<sub>1−x</sub>/ZnO/Al 300 nm.
Device fabrication and structural characterisation: F. Gül and H. Efeoğlu, *Ceramics International*, 2017, **43**, 10770–10775.

Contact: Fatih Gül, Recep Tayyip Erdoğan University, fatih.gul@erdogan.edu.tr

## License

- Code (`code/`, `sim/`): MIT License — see [LICENSE](LICENSE).
- Data (`raw/`, `processed/`): CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

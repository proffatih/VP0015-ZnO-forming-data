VP0015 data and code archive (ESI)
raw/            original I-V-t data files (Keithley 2400, 2014) of samples SPT445, SPT444, SPT441, SPT439
raw/setup/      set-up file of each measurement (voltage limits, step, loops, current limit [value in A], time stamp)
processed/      per-file and per-loop tables, pristine I-V medians, statistics and model summaries (CSV/JSON)
code/           Python scripts; run_all.sh regenerates all numbers and figures (data paths are set at the top of each script)
sim/            FreeFEM 4.15 scripts: forming2.edp (model), verify_coax*.edp (verification), getARGV.idp
Device structures: SPT445 Al/ZnO/Al 30 nm; SPT444 Al/ZnO/ZnO1-x/ZnO/Al 30 nm; SPT441 Al/ZnO/Al 300 nm; SPT439 Al/ZnO/ZnO1-x/ZnO/Al 300 nm.

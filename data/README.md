# Data

The CTU-CHB Intrapartum Cardiotocography Database v1.0.0 is not redistributed here.
It is openly available from PhysioNet under its own terms:
<https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/>

The notebook downloads it into `data/ctu-chb/` (552 records, `*.hea` and `*.dat`)
the first time it runs, using `wfdb`. To use a copy you already have, set the
environment variable `CTU_DATA_DIR` to its folder (the one containing `RECORDS`).

Please cite the database:

- V. Chudáček et al., "Open access intrapartum CTG database," *BMC Pregnancy and Childbirth*, 14:16, 2014. doi:10.1186/1471-2393-14-16
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, 101(23):e215–e220, 2000. doi:10.1161/01.CIR.101.23.e215

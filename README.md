# PMT Decay: replication code

Code for *PMT Decay*: every step from the raw household surveys to the tables,
figures and numbers in the paper. This repository holds code only. The survey
data and the other inputs listed below must be obtained separately (see
[Data](#data)).

## Layout

```
data_cleaning/            one notebook per country: raw surveys -> Data/<country>.csv
pmt_weights.py            survey-weight helpers shared by every stage
selective_reassessment/   stage 1: selective reassessment and the policy simulation inputs
run_robust_models.py      stage 2: distributionally robust models
ML/                       stage 3: five-model comparison (LASSO, OLS, Stepwise, RF, GB)
run_register_decay.py     stage 4: register decay (Appendix C)
PMT_Replication/          stage 5: one script per table and figure
  collect_inputs.py       copies the stage 1-4 results into PMT_Replication/inputs/
  run_all.py              runs every table/figure script in order
  code/                   table_*.py, figure_*.py, policy_simulation.py, ...
  paper_tables/           the paper's captions and notes, put around each generated table
run_full_rerun.sh         runs stages 1-5 in order
tests/                    tests for pmt_weights.py
External Data/README.md   sources of the public data snapshots
```

Every script runs from the repository root (stage 1 from its own folder; see
`run_full_rerun.sh`) and uses relative paths, so the data folders below must
sit inside the repository.

## Data

None of these files are in the repository.

**1. Household surveys** (`Data/Raw/<country>/`). Panel surveys, used under
their providers' terms:

| Country | Survey | Waves |
|---|---|---|
| Ethiopia | Ethiopia Socioeconomic Survey (LSMS-ISA), World Bank Microdata Library | 2011, 2013, 2015 |
| Ghana | Ghana Socioeconomic Panel Survey (EGC-ISSER) | 2009, 2013, 2017 |
| Nigeria | General Household Survey-Panel (LSMS-ISA), World Bank Microdata Library | 2010, 2012, 2015, 2018 |
| Peru | Encuesta Nacional de Hogares (ENAHO) panel 2015-2019, INEI | 2015-2019 |
| Tanzania | National Panel Survey (LSMS-ISA), World Bank Microdata Library | 2008, 2010, 2012, 2014, 2019 |
| Uganda | Uganda National Panel Survey (LSMS-ISA), World Bank Microdata Library | 2009, 2010, 2011, 2013, 2015 |

The notebooks read the files under the folder names each provider uses; the
paths are at the top of each notebook. They also read
`Data/Raw/price_indices.csv` (IMF World Economic Outlook price indices and PPP
conversion rates, by country and year).

**2. Public data snapshots** (`External Data/`): World Bank WDI, UN household
size, UN World Population Prospects 2024, Global Data Lab household size, and
the survey costs transcribed from published papers
(`External Data/SurveyCosts/`). See `External Data/README.md` for sources.

**3. Real-world program data** (`Real World Programs/`): social assistance
expenditure (World Bank ASPIRE), social registry coverage and household size,
used for Table 4.

## Running

Python 3.9; install the packages with `pip install -r requirements.txt`. The
tables are also compiled to PDF if `pdflatex` is installed.

1. **Clean the data.** Run each notebook in `data_cleaning/` (for example
   `jupyter nbconvert --execute --inplace data_cleaning/Ethiopia.ipynb`). They
   write `Data/<country>.csv`; `Uganda_register.ipynb` writes
   `Data/Uganda_register.csv` for the register-decay stage.
2. **Run everything else.**
   ```bash
   bash run_full_rerun.sh
   ```
   This runs stages 1-5 and writes the tables to
   `PMT_Replication/output/tables/`, the figures to
   `PMT_Replication/output/figures/`, and the numbers quoted in the text to
   `PMT_Replication/output/text_numbers.txt`. Logs go to `logs/full_rerun/`.
   Each stage skips results that already exist, so rerunning the script
   resumes after an interruption; move the result folders aside to start
   over.
3. **Tables and figures only.** Once stages 1-4 have run:
   ```bash
   cd PMT_Replication
   python collect_inputs.py
   python run_all.py                    # everything, about 15 minutes
   python run_all.py table_3 figure_1   # selected outputs
   ```

**Run time.** About 12 hours on an 8-core Apple M2 with 8 GB of memory using
7 parallel jobs: stage 1 about 4.5 hours, stage 2 about 5 hours, stage 3
about 1.5 hours, stage 4 about 10 minutes, stage 5 about 20 minutes. Every
stage uses 100 bootstrap train/test splits with fixed seeds (0-99).

## Outputs

| Output | Script | Stage that produces its inputs |
|---|---|---|
| Table 1 | none (literature review) | |
| Table 2 | `table_2.py` | data cleaning |
| Table 3, Tables S3, S4, S7, Figures 1, S1, S8 | `table_3.py`, `table_s3.py`, `table_s4.py`, `table_s7.py`, `figure_1.py`, `figure_s1.py`, `figure_s8.py` | 1 |
| Table 4, Figures 4, S3 | `policy_simulation.py`, then `table_4.py`, `figure_4.py`, `figure_s3.py` | 1 (and Real World Programs, External Data) |
| Figure 3, Figure S7 | `figure_3.py`, `figure_s7.py` | 1 |
| Table 5, Table S8, Figure 2 | `table_5.py`, `table_s8.py`, `figure_2.py` | 2 |
| Figure S9 | `figure_s9.py` | 2 |
| Tables S5, S6, Figure S2 | `table_s5.py`, `table_s6.py`, `figure_s2.py` | 3 |
| Tables S1, S2, S9 | `table_s1.py`, `table_s2.py`, `table_s9.py` | External Data |
| Tables S10, S11 | `table_s10.py`, `table_s11.py` | 4 |
| Figures S4, S5, S6 | `figure_s4.py`, `figure_s5.py`, `figure_s6.py` | data cleaning |
| Numbers in the text | `text_numbers.py` | all of the above |

The ML stage can also run on a Slurm cluster: `ML/submit_all_bootstrap_arrays.sh`
submits one array job per country and model, and `ML/aggregate_ml_bootstraps.sh`
aggregates the results.

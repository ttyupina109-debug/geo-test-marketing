# Reproducible Python notebooks

## Input and privacy

- Deliver a Jupyter `.ipynb` when the user asks for a notebook. Scope the notebook to the requested stages. Distinguish a design notebook from a results notebook so it can run with the data that exist at that stage.
- Default to a self-contained synthetic example with a fixed seed. Match the declared schema and aggregation grain. When real data stay with the user, ask only for the schema, metric definitions and other details that materially affect the calculation. Label any example columns and assumptions.
- Show how to switch to a local file in the load cell. Keep real data, identifiers, credentials and real-data cell outputs out of shared artifacts. Run the local-file path without a network connection once dependencies are available. Include SQL or API extraction only on request, in its own step. Use the requested dialect, read-only queries and the user's authorized environment. Keep synthetic verification independent of those systems.

## Structure and implementation

- Use English Markdown, code, comments and docstrings. Precede every code cell with an English heading and explain its purpose, business or mathematical logic, and expected output. Use a dedicated imports cell. Keep editable parameters near first use, define shared values once and avoid a centralized configuration cell by default.
- Separate loading, preparation, design or estimation, interpretation, plots and any requested export into meaningful stages. Show a compact diagnostic, table or chart after each stage. Define the unit, grain, population, dates, metric and decision threshold where used. Keep intermediate precision and round at presentation.
- Use readable pandas and descriptive snake_case names. Keep functions near first use and give them English docstrings covering inputs, outputs and material assumptions. Keep helpers lightweight. Reuse the skill's calculators and record the Python version and dependencies needed to run them. Provide any required helper files or a versioned setup instruction so the notebook works outside the author's environment.
- Make required stages runnable from top to bottom without hidden state. Prefer targeted checks that change interpretation or prevent wrong results. Explain material exclusions, missing outcomes, invalid denominators and outliers. Separate statistical uncertainty from business decisions. Never hide an execution error with a broad exception handler.

## Checks for this experiment

- **Design.** Audit the geo-by-date outcome and spend panel, assignment unit, calendar, spillover and feasibility of planned delivery. Check the proposed design and power on historical or simulated data as appropriate. Explain exclusions, lag, calendar and the comparison between the test and control markets.
- **Analysis.** Respect declared assignments and windows. Audit delivery, coverage, carryover and pre-period fit as applicable. Align dates for KPI and spend. Reuse `geo_tools.py`, `geox_tools.py` or `ad_delivery.py` as needed. Show effect and uncertainty, suitable placebo or robustness checks, and iROAS or cost per incremental outcome when justified. Require verified randomized assignment for randomization inference.

## Final execution and delivery

1. After the final edit, start a fresh kernel and execute every cell on the default synthetic fixture from top to bottom. Run the notebook itself, including the selected analysis, tables, plots and requested exports. Use Jupyter **Restart Kernel and Run All** or an equivalent batch run, for example:

   ```bash
   jupyter nbconvert --to notebook --execute --output analysis.executed.ipynb analysis.ipynb
   ```

2. If a local CSV or Parquet input path is implemented, also run it end to end using a fixture in that format. Exercise optional modes that are needed for the user's request. Never query production or write to an external system to verify a notebook unless authorized.
3. Check that required outputs exist, the result agrees with a simple reference or the expected behavior of the synthetic data within a stated tolerance, and deliberate problems such as incomplete coverage produce the expected warning or stop. Check that optional paths are reported as such. After a fix, rerun the complete affected mode from a clean kernel.
4. Deliver the notebook and concise run instructions. State the data modes and sections actually executed, which outputs were verified, and any blockers or skipped paths. When the environment lacks Jupyter, a dependency or authorized data, state exactly what remains unverified. Report execution on real data only if it was authorized and performed. For edits delivered in chat, give the full replacement cell and heading and identify the downstream cells to rerun.

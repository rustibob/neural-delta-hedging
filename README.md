# Learning How Much to Rebalance a Delta Hedge Under Transaction Costs

Rustam Mirkishili  
Advanced Machine Learning, Imperial College London

Can a neural network choose a daily stock holding that reduces losses in the worst hedging outcomes? The network learns from complete, simulated 20-day hedges of a European call. Each order costs 0.10% of its traded value, including the opening trade and liquidation. The evaluation measures expected shortfall (ES), the average terminal loss on each strategy’s worst 5% of paths.

Start with the [report](report/Report.pdf) or open the [executed notebook](notebook.ipynb) to inspect the data, fitted policies and figures.

## Experiments

| Directory | Question | Result |
|---|---|---|
| [Daily hedge](studies/daily_hedge/) | How does the neural policy compare with a schedule and a fixed no-trade band? | On 20,000 test paths, ES was \$1.152 per call for the network, \$1.338 for daily delta and \$1.289 for the band. The band had the lowest mean loss. |
| [Independent sample](studies/independent_sample/) | Does the ranking repeat when the frozen policies face new price paths? | On 20,000 further paths, ES was \$1.133, \$1.302 and \$1.251, respectively. |
| [Inventory](studies/inventory/) | How much does observing the previous holding add? | On a third sample of 20,000 paths, the full network saved 0.41 cents per call against a network retrained on price and time alone (paired 95% interval 0.05–0.80 cents). A daily delta rule with one fitted volatility multiplier captured 91.2% of the full network’s ES improvement over ordinary daily delta. |
| [Trade timing](studies/trade_timing/) | What happens if the only choice is to hold or rebalance fully to delta? | In a separate 30-day setting, a fixed trigger beat the ten fitted binary policies on average by 21.98 cents of ES per call (paired 95% interval 21.30–22.65 cents). |

The main experiment used 8,000 training and 8,000 validation paths. The first test seed was issued after model and benchmark selection. The inventory comparison was designed after the first two samples had been analysed. Its controls were fixed before the third test seed was issued. The design records specify which decisions preceded each evaluation.

- [Daily hedge protocol](studies/daily_hedge/Protocol.md)
- [Independent sample plan](studies/independent_sample/plan.json)
- [Inventory comparison protocol](studies/inventory/Protocol.md)

## Running the project

From the extracted project directory, create a Python environment. The reference environment uses CPython 3.14 on macOS with Apple silicon.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python reproduce.py` | Runs the numerical checks, evaluates the saved policies on the recorded price paths and compares results with the submission. |
| `python reproduce.py --refit` | Also repeats the seven main and six inventory-control fits. Numerical libraries and hardware can affect optimiser trajectories. The trade-timing study replays its ten saved policies. |
| `jupyter execute --inplace notebook.ipynb` | Runs the notebook and regenerates all eight figures. The saved notebook already displays the figures offline. |

The numerical checks use the published seeds. The dated manifests contain the filenames recorded at the time of each experiment. The runner restores that layout in a temporary directory to verify the original checksums.

## Files

- [Analysis](analysis/) contains the plotting functions and the calculations behind the order counts, sensitivity to the previous holding and final-day tail losses.
- [Figures](figures/) contains the eight images shared by the paper and the notebook.
- [Report.tex](report/Report.tex) contains the manuscript, tables and bibliography. To rebuild the PDF, run `pdflatex -halt-on-error Report.tex` twice from the `report` directory.

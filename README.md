# sg-workshop-2026-flow
Flow matching demo for the CCRS workshop.

## Setup (JASMIN)

### 1. Login to JASMIN

Login to the JASMIN notebook service (https://notebooks.jasmin.ac.uk/)

### 2. Clone the repo

Open a terminal and navigate to the directory where you would like to run the demo. Clone the repository:
```bash
git clone https://github.com/mo-tomaswetherell/sg-workshop-2026-flow.git
```

Switch to the branch which is setup for JASMIN:
```bash
git switch jasmin_paths
```

### 3. Create the conda environment

Create the environment required for this demo and register it as a Jupyter kernel so the `sg-fm-demo` kernel the notebooks expect appears in JupyterLab:

```bash
conda env create -n sg-fm-demo -f requirements.yaml
conda activate sg-fm-demo
python -m ipykernel install --user --name sg-fm-demo --display-name sg-fm-demo
```

### 4. Open the training notebook

Navigate to the training notebook and select the `sg-fm-demo` kernel.

---

See the [codebase](https://github.com/mo-tomaswetherell/mo-flow-sg) associated with our paper 'Flow Matching for Convective-Scale Precipitation Downscaling'. 

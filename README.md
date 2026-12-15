# sg-workshop-2026-flow
Flow matching demo for the CCRS workshop.

## Setup (Azure ML)

### 1. Create a GPU enabled compute instance

Go to the ai4cliimate-scratch workspace on Azure ML ([Azure ML](https://ml.azure.com/?wsid=/subscriptions/79c7890c-2a30-44ef-aa8d-419d25b7bb8e/resourcegroups/rg-AI4-Climate/providers/Microsoft.MachineLearningServices/workspaces/ai4climate-scratch&tid=17f18161-20d7-4746-87fd-50fe3e3b6619))

Create a GPU enabled compute instance and start running it.

### 2. Clone the repo

After starting the compute instance, open the terminal and navigate to the directory where you would like to run the demo. Clone the repository:
```bash
git clone https://github.com/mo-tomaswetherell/sg-workshop-2026-flow.git
```

Switch to the branch which is setup for Azure ML:
```bash
git switch azure_paths
```

### 3. Create the conda environment

Create the environment required for this demo and register it as a Jupyter kernel so the `sg-fm-demo` kernel the notebooks expect appears in JupyterLab:

```bash
conda env create -n sg-fm-demo -f requirements.yaml
conda activate sg-fm-demo
python -m ipykernel install --user --name sg-fm-demo --display-name sg-fm-demo
```

### 4. Start JupyterLab

From the compute instance, open JupyterLab, open the training notebook and select the `sg-fm-demo` kernel.


---

See the [codebase](https://github.com/mo-tomaswetherell/mo-flow-sg) associated with our paper 'Flow Matching for Convective-Scale Precipitation Downscaling'. 

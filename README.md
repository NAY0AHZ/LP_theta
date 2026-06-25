# LP_Layup_Reconstruction_Web

A Streamlit web app for the final step of the research workflow:

```text
optimized lamination parameters
→ layup reconstruction
→ candidate actual stacking sequences
→ Abaqus Composite Layup validation
```

## Features

- Input optimized target lamination parameters:
  - `ξA1*`, `ξA2*`, `ξA3*`, `ξA4*`
  - `ξD1*`, `ξD2*`, `ξD3*`, `ξD4*`
- Set:
  - number of plies
  - candidate angle set
  - symmetric constraint
  - balanced constraint
  - max consecutive same-angle plies
- Search methods:
  - random
  - exhaustive with candidate limit
- Output:
  - Top-K reconstructed layups
  - reconstructed `ξA` and `ξD`
  - error metrics
  - CSV export
  - JSON export for best layup

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

or:

```bash
python -m streamlit run app.py
```

## Deploy to Streamlit Cloud

1. Upload this folder to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Select the repository.
4. Set the main file path to:

```text
app.py
```

5. Deploy.

## Notes

This web app does not run Abaqus. It only reconstructs stacking sequences from optimized lamination parameters. The selected layups should be validated later in Abaqus using `Composite Layup`.

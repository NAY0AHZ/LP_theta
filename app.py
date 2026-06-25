from __future__ import annotations

import json
import numpy as np
import pandas as pd
import streamlit as st

from scripts.reconstruct import (
    parse_angle_set,
    ReconstructionSettings,
    random_reconstruction,
    exhaustive_reconstruction,
    results_to_rows,
)

st.set_page_config(page_title="LP Layup Reconstruction", page_icon="🧱", layout="wide")

st.title("Lamination Parameters → Layup Reconstruction")
st.caption("输入 Isight 优化后的层合参数，搜索可制造的实际铺层序列。")

with st.expander("工具定位", expanded=False):
    st.markdown(
        """
这个网页工具对应研究流程中的最后一步：

```text
Isight 得到最优层合参数 ξA*, ξD*
        ↓
小软件 2：铺层角度重构
        ↓
候选实际铺层 [θ1 / θ2 / ... / θn]
        ↓
回代 Abaqus Composite Layup 验证
```

当前版本采用等厚铺层。对于对称层合板，程序实际搜索半铺层，然后镜像得到完整铺层。
        """
    )

st.sidebar.header("Search Settings")
nplies = st.sidebar.number_input("Number of plies", min_value=2, max_value=200, value=16, step=2)
angle_text = st.sidebar.text_input("Candidate angle set / deg", value="0,45,-45,90")
symmetric = st.sidebar.checkbox("Symmetric layup", value=True)
balanced = st.sidebar.checkbox("Balanced layup", value=True)
limit_consecutive = st.sidebar.checkbox("Limit max consecutive same-angle plies", value=True)
max_consecutive = st.sidebar.number_input("Maximum consecutive plies", min_value=1, max_value=20, value=4, step=1) if limit_consecutive else None
method = st.sidebar.selectbox("Search method", ["Random", "Exhaustive"], index=0)
random_samples = st.sidebar.number_input("Random samples", min_value=100, max_value=1000000, value=50000, step=1000)
top_k = st.sidebar.number_input("Top K", min_value=1, max_value=200, value=20, step=1)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999999, value=0, step=1)

st.subheader("1. Target Lamination Parameters")

cA, cD = st.columns(2)
with cA:
    st.markdown("### Target ξA*")
    xiA1 = st.number_input("ξA1*", value=0.20, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiA2 = st.number_input("ξA2*", value=-0.10, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiA3 = st.number_input("ξA3*", value=0.00, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiA4 = st.number_input("ξA4*", value=0.00, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
with cD:
    st.markdown("### Target ξD*")
    xiD1 = st.number_input("ξD1*", value=0.50, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiD2 = st.number_input("ξD2*", value=-0.20, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiD3 = st.number_input("ξD3*", value=0.00, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")
    xiD4 = st.number_input("ξD4*", value=0.00, min_value=-1.5, max_value=1.5, step=0.01, format="%.8f")

target_xiA = np.array([xiA1, xiA2, xiA3, xiA4], dtype=float)
target_xiD = np.array([xiD1, xiD2, xiD3, xiD4], dtype=float)

if np.any(np.abs(target_xiA) > 1.0) or np.any(np.abs(target_xiD) > 1.0):
    st.warning("Some target lamination parameters are outside [-1, 1]. This may be infeasible for real layups.")

st.subheader("2. Objective Weights")
w1, w2 = st.columns(2)
with w1:
    st.markdown("### Weights for ξA error")
    wA = [st.number_input(f"weight ξA{i}", min_value=0.0, value=1.0, step=0.1, key=f"wA{i}") for i in range(1, 5)]
with w2:
    st.markdown("### Weights for ξD error")
    wD = [st.number_input(f"weight ξD{i}", min_value=0.0, value=1.0, step=0.1, key=f"wD{i}") for i in range(1, 5)]

weight_xiA = np.array(wA, dtype=float)
weight_xiD = np.array(wD, dtype=float)

st.subheader("3. Run Reconstruction")

try:
    angle_set = parse_angle_set(angle_text)
    search_n = int(nplies // 2) if symmetric else int(nplies)
    candidate_count = len(angle_set) ** search_n
    st.info(
        f"Angle set = {angle_set}. "
        f"Search variables = {search_n}. "
        f"Full exhaustive candidates = {candidate_count:,}."
    )
except Exception as exc:
    st.error(f"Invalid angle set: {exc}")
    angle_set = []

run = st.button("Run layup reconstruction", type="primary")

if run:
    if not angle_set:
        st.stop()
    if symmetric and nplies % 2 != 0:
        st.error("Symmetric layup requires an even number of plies.")
        st.stop()

    settings = ReconstructionSettings(
        nplies=int(nplies),
        angle_set=angle_set,
        target_xiA=target_xiA,
        target_xiD=target_xiD,
        weight_xiA=weight_xiA,
        weight_xiD=weight_xiD,
        symmetric=symmetric,
        balanced=balanced,
        max_consecutive=int(max_consecutive) if max_consecutive is not None else None,
        top_k=int(top_k),
        random_samples=int(random_samples),
        seed=int(seed),
    )

    try:
        with st.spinner("Searching layups..."):
            if method == "Random":
                results = random_reconstruction(settings)
            else:
                results = exhaustive_reconstruction(settings, max_candidates=200000)

        if not results:
            st.warning("No feasible candidates were found under the current constraints.")
            st.stop()

        df = pd.DataFrame(results_to_rows(results))
        st.success(f"Found {len(df)} candidate layups. Best objective = {df.iloc[0]['objective']:.6e}")

        st.subheader("4. Top Candidate Layups")
        st.dataframe(df, use_container_width=True)

        best = results[0]
        st.subheader("5. Best Layup Detail")

        b1, b2, b3 = st.columns(3)
        b1.metric("Objective", f"{best['objective']:.6e}")
        b2.metric("Max |ξA error|", f"{best['max_abs_errA']:.6e}")
        b3.metric("Max |ξD error|", f"{best['max_abs_errD']:.6e}")

        st.markdown("### Best layup sequence")
        st.code(best["layup_string"], language="text")

        comp = pd.DataFrame({
            "parameter": ["ξA1", "ξA2", "ξA3", "ξA4", "ξD1", "ξD2", "ξD3", "ξD4"],
            "target": list(target_xiA) + list(target_xiD),
            "reconstructed": list(best["xiA"]) + list(best["xiD"]),
            "error": list(best["errA"]) + list(best["errD"]),
        })
        st.dataframe(comp, use_container_width=True)

        st.download_button(
            "Download reconstruction results CSV",
            data=df.to_csv(index=False),
            file_name="layup_reconstruction_results.csv",
            mime="text/csv",
        )

        config = {
            "target_xiA": target_xiA.tolist(),
            "target_xiD": target_xiD.tolist(),
            "weights_xiA": weight_xiA.tolist(),
            "weights_xiD": weight_xiD.tolist(),
            "settings": {
                "nplies": int(nplies),
                "angle_set": angle_set,
                "symmetric": symmetric,
                "balanced": balanced,
                "max_consecutive": int(max_consecutive) if max_consecutive is not None else None,
                "method": method,
                "random_samples": int(random_samples),
                "seed": int(seed),
                "top_k": int(top_k),
            },
            "best_layup": best["layup"],
            "best_layup_string": best["layup_string"],
            "best_xiA": best["xiA"].tolist(),
            "best_xiD": best["xiD"].tolist(),
            "best_objective": best["objective"],
        }
        st.download_button(
            "Download best layup JSON",
            data=json.dumps(config, indent=2),
            file_name="best_layup_reconstruction.json",
            mime="application/json",
        )

    except Exception as exc:
        st.error(f"Reconstruction failed: {exc}")

with st.expander("How ξA and ξD are computed", expanded=False):
    st.markdown(
        """
For a layup sequence `[θ1 / θ2 / ... / θn]`, the extensional lamination parameters are computed as the average of:

```text
cos(2θ), cos(4θ), sin(2θ), sin(4θ)
```

The bending lamination parameters use the same angular functions, but with a `z²` thickness weight.

For symmetric layups, this tool searches the half-stack and mirrors it to form the full layup.
        """
    )

st.divider()
st.caption("LP_Layup_Reconstruction_Web | Final reconstruction step: ξ* → actual stacking sequence")

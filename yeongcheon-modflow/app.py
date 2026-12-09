import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import flopy

st.set_page_config(page_title="영천시 지하수 모의", layout="wide")
st.title("영천시 신녕면 지하수위 변화 분석")
st.warning("교육·연구용 개념모델입니다. 실제 영천시 관측값으로 보정되지 않았으며 모든 입력조건과 양수정은 가정값입니다.")

@st.cache_resource(show_spinner="MODFLOW 6 실행파일 준비 중")
def locate_mf6():
    external = os.environ.get("MF6_EXE") or shutil.which("mf6")
    if external and Path(external).is_file():
        return str(external)
    folder = Path(tempfile.gettempdir()) / "yeongcheon_mf6_bin"
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "mf6"
    if exe.is_file():
        exe.chmod(exe.stat().st_mode | 0o111)
        return str(exe)
    try:
        from flopy.utils.get_modflow import run_main
        run_main(str(folder), subset="mf6", quiet=True)
    except Exception as exc:
        raise RuntimeError("MODFLOW 6 자동 설치 실패: " + str(exc)) from exc
    if not exe.is_file():
        raise RuntimeError("설치 후 mf6 실행파일을 찾을 수 없습니다.")
    exe.chmod(exe.stat().st_mode | 0o111)
    return str(exe)

def calculate(exe, q, k, sy, rain, ratio, years, dx):
    n = int(5000 / dx)
    steps = int(years * 12)
    with tempfile.TemporaryDirectory(prefix="yeongcheon_") as work:
        sim = flopy.mf6.MFSimulation(sim_name="yc", exe_name=exe, sim_ws=work)
        flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=1,
                              perioddata=[(years * 365.0, steps, 1.0)])
        flopy.mf6.ModflowIms(sim, complexity="COMPLEX", outer_dvclose=1e-6, inner_dvclose=1e-7)
        gw = flopy.mf6.ModflowGwf(sim, modelname="yc", save_flows=True,
                                 newtonoptions="NEWTON UNDER_RELAXATION")
        flopy.mf6.ModflowGwfdis(gw, nlay=1, nrow=n, ncol=n,
                               delr=dx, delc=dx, top=120, botm=20)
        flopy.mf6.ModflowGwfic(gw, strt=110)
        flopy.mf6.ModflowGwfnpf(gw, icelltype=1, k=k)
        flopy.mf6.ModflowGwfsto(gw, iconvert=1, ss=1e-5, sy=sy, transient={0: True})
        borders = [((0, i, j), 110.0) for i in range(n) for j in range(n)
                   if i in (0, n-1) or j in (0, n-1)]
        flopy.mf6.ModflowGwfchd(gw, stress_period_data=borders)
        recharge = np.full((n, n), rain / 1000.0 * ratio / 100.0 / 365.0)
        recharge[[0, -1], :] = 0
        recharge[:, [0, -1]] = 0
        flopy.mf6.ModflowGwfrcha(gw, recharge=recharge)
        wells = [((0, int(y / dx), int(x / dx)), -q / 4.0)
                 for y in (2000, 3000) for x in (2000, 3000)]
        flopy.mf6.ModflowGwfwel(gw, stress_period_data=wells)
        flopy.mf6.ModflowGwfoc(gw, head_filerecord="yc.hds",
                               budget_filerecord="yc.cbc",
                               saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
                               printrecord=[("BUDGET", "ALL")])
        sim.write_simulation(silent=True)
        success, messages = sim.run_simulation(silent=True, report=True)
        if not success:
            raise RuntimeError("MODFLOW 계산 실패:\n" + "\n".join(messages[-25:]))
        h = gw.output.head()
        times = np.asarray(h.get_times())
        heads = np.asarray(h.get_alldata()[:, 0, :, :])
        if not np.isfinite(heads).all() or (heads <= 20).any() or (heads > 1e10).any():
            raise ValueError("수두 결과에 비정상값/건조 셀이 포함됩니다. 입력조건을 변경하세요.")
        balance = flopy.utils.Mf6ListBudget(str(Path(work) / "yc.lst")).get_incremental()
        discrepancy = float(np.max(np.abs(balance["PERCENT_DISCREPANCY"])))
        return times, heads, discrepancy

with st.sidebar:
    st.header("입력조건 (모두 가정값)")
    q = st.number_input("기준 총양수량 (m³/day)", min_value=0.0, max_value=100000.0, value=10000.0)
    k = st.number_input("수리전도도 (m/day)", min_value=0.01, max_value=100.0, value=5.0)
    sy = st.number_input("비산출률", min_value=0.01, max_value=0.5, value=0.15)
    rain = st.number_input("연강수량 (mm)", min_value=0.0, max_value=3000.0, value=1000.0)
    ratio = st.slider("함양률 (%)", 0, 50, 15)
    years = st.selectbox("모의기간 (년)", [5, 10, 20], index=1)
    dx = st.selectbox("격자 크기 (m)", [100, 50])
    start = st.button("MODFLOW 6 계산 시작", type="primary")

if start:
    st.session_state.pop("results", None)
    try:
        with st.spinner("MODFLOW 6 설치 확인 및 5개 시나리오 계산"):
            exe = locate_mf6()
            results = {}
            for name, factor in [("-30%", .7), ("-20%", .8), ("기준", 1.0),
                                 ("+20%", 1.2), ("+30%", 1.3)]:
                results[name] = calculate(exe, q * factor, k, sy, rain, ratio, years, dx)
        st.session_state.results = (results, dx, q)
    except Exception as exc:
        st.error(f"실제 MODFLOW 실행 실패: {exc}")
        st.info("실패 시 임의 예측치를 표시하지 않습니다. 설치/계산 로그를 확인하세요.")

if "results" in st.session_state:
    results, grid, base_q = st.session_state.results
    summaries, series = [], []
    for name, (times, heads, error) in results.items():
        interior = heads[:, 1:-1, 1:-1]
        final = interior[-1]
        summaries.append({"시나리오": name, "최대 하강량 (m)": float(110 - final.min()),
                          "평균 수위 변화 (m)": float(final.mean() - 110),
                          "최대 물수지 오차 (%)": error})
        for t, mean in zip(times, interior.mean(axis=(1, 2))):
            series.append({"시나리오": name, "경과연수": float(t / 365.0),
                           "평균 수두 (m)": float(mean)})
    summary = pd.DataFrame(summaries)
    trajectory = pd.DataFrame(series)
    st.subheader("시나리오별 계산결과")
    st.caption(f"계산 완료: 총양수량 {base_q:g} m³/day, 격자 {grid}m")
    st.dataframe(summary, use_container_width=True)
    st.plotly_chart(px.line(trajectory, x="경과연수", y="평균 수두 (m)",
                            color="시나리오"), use_container_width=True)
    selected = st.selectbox("공간분포 표시", list(results))
    heads = results[selected][1]
    idx = st.slider("저장된 시간단계", 1, len(heads), len(heads)) - 1
    st.plotly_chart(px.imshow(heads[idx], color_continuous_scale="Viridis",
                              labels={"color": "수두 (m)"}), use_container_width=True)
    st.plotly_chart(px.imshow(110 - heads[idx], color_continuous_scale="RdBu_r",
                              labels={"color": "초기수두 대비 변화량 (m)"}), use_container_width=True)
    st.download_button("요약 CSV", summary.to_csv(index=False).encode("utf-8-sig"),
                       file_name="yeongcheon_summary.csv")
    st.download_button("시계열 CSV", trajectory.to_csv(index=False).encode("utf-8-sig"),
                       file_name="yeongcheon_timeseries.csv")
    if summary["최대 물수지 오차 (%)"].max() > .1:
        st.warning("물수지 오차 0.1% 초과: 모델 조건 재검토 필요")
else:
    st.info("왼쪽에서 입력조건을 확인한 뒤 MODFLOW 6 계산 시작을 누르세요.")

st.caption("검증 상태: 실제 관측수위 보정·이론해 비교 미수행. 수치해석 성공/실패는 실행 뒤에만 확인할 수 있습니다.")

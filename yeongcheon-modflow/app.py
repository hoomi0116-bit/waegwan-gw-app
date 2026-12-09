import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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

def calculate(exe, q, k, sy, monthly_rain, ratio, years, dx):
    n = int(5000 / dx)
    steps = int(years * 12)
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    with tempfile.TemporaryDirectory(prefix="yeongcheon_") as work:
        sim = flopy.mf6.MFSimulation(sim_name="yc", exe_name=exe, sim_ws=work)
        flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=steps,
                              perioddata=[(float(month_days[m % 12]), 1, 1.0) for m in range(steps)])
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
        # Each stress period uses its own monthly rainfall (mm/month).
        # Recharge input is converted to m/day using that calendar month's days.
        recharge_by_month = {}
        for m in range(steps):
            recharge_rate = (float(monthly_rain[m % 12]) / 1000.0
                             * ratio / 100.0 / month_days[m % 12])
            recharge = np.full((n, n), recharge_rate, dtype=float)
            recharge[[0, -1], :] = 0
            recharge[:, [0, -1]] = 0
            recharge_by_month[m] = recharge
        flopy.mf6.ModflowGwfrcha(gw, recharge=recharge_by_month)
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
    ratio = st.slider("함양률 (%)", 0, 50, 15)
    years = st.selectbox("모의기간 (년)", [5, 10, 20], index=1)
    dx = st.selectbox("격자 크기 (m)", [100, 50])
    st.caption("월강우량은 본문 표에서 개별 수정할 수 있습니다.")
    start = st.button("MODFLOW 6 계산 시작", type="primary")

st.subheader("월별 강우량 입력 (mm/월)")
st.caption("아래 12개월 입력값은 계절적 분포를 보여주기 위한 가정값입니다. 실제 영천 월강수량이 아닙니다. "
           "동일한 월별 패턴이 선택한 모의기간 동안 매년 반복됩니다.")
default_monthly_rain = pd.DataFrame({
    "월": list(range(1, 13)),
    "강우량 (mm/월)": [25.0, 35.0, 55.0, 80.0, 100.0, 150.0, 230.0, 190.0, 80.0, 35.0, 15.0, 5.0],
})
edited_rain = st.data_editor(
    default_monthly_rain, use_container_width=True, hide_index=True,
    disabled=["월"], key="monthly_rain_editor",
    column_config={"강우량 (mm/월)": st.column_config.NumberColumn(
        "강우량 (mm/월)", min_value=0.0, max_value=3000.0, step=1.0, required=True)},
)
monthly_rain = edited_rain["강우량 (mm/월)"].to_numpy(dtype=float)
rain_valid = bool(np.isfinite(monthly_rain).all() and (monthly_rain >= 0).all())
st.metric("입력한 12개월 강우량 합계 (참고)", f"{monthly_rain.sum():,.1f} mm")
if not rain_valid:
    st.error("월별 강우량은 비어 있지 않은 0 이상의 숫자로 입력하세요.")
st.bar_chart(pd.DataFrame({"월": [f"{m}월" for m in range(1, 13)], "강우량(mm)": monthly_rain}).set_index("월"))


if start and rain_valid:
    st.session_state.pop("results", None)
    try:
        with st.spinner("MODFLOW 6 설치 확인 및 5개 시나리오 계산"):
            exe = locate_mf6()
            results = {}
            for name, factor in [("-30%", .7), ("-20%", .8), ("기준", 1.0),
                                 ("+20%", 1.2), ("+30%", 1.3)]:
                results[name] = calculate(exe, q * factor, k, sy, monthly_rain, ratio, years, dx)
        st.session_state.results = (results, dx, q, monthly_rain.copy())
    except Exception as exc:
        st.error(f"실제 MODFLOW 실행 실패: {exc}")
        st.info("실패 시 임의 예측치를 표시하지 않습니다. 설치/계산 로그를 확인하세요.")

if "results" in st.session_state:
    results, grid, base_q, rain_used = st.session_state.results
    summaries, series, monthly_series = [], [], []
    for name, (times, heads, error) in results.items():
        interior = heads[:, 1:-1, 1:-1]
        final = interior[-1]
        summaries.append({"시나리오": name, "최대 하강량 (m)": float(110 - final.min()),
                          "평균 수위 변화 (m)": float(final.mean() - 110),
                          "최대 물수지 오차 (%)": error})
        for m, (t, mean) in enumerate(zip(times, interior.mean(axis=(1, 2)))):
            series.append({"시나리오": name, "경과연수": float(t / 365.0),
                           "평균 수두 (m)": float(mean)})
            monthly_series.append({
                "시나리오": name,
                "경과월": m + 1,
                "연차": m // 12 + 1,
                "월": m % 12 + 1,
                "월강우량 (mm)": float(rain_used[m % 12]),
                "월말 평균 수두 (m)": float(mean),
                "초기수두 대비 변화 (m)": float(mean - 110.0),
            })
    summary = pd.DataFrame(summaries)
    trajectory = pd.DataFrame(series)
    monthly_df = pd.DataFrame(monthly_series)
    st.subheader("시나리오별 계산결과")
    st.caption(f"계산 완료: 총양수량 {base_q:g} m³/day, 격자 {grid}m")
    st.dataframe(summary, use_container_width=True)
    st.plotly_chart(px.line(trajectory, x="경과연수", y="평균 수두 (m)",
                            color="시나리오"), use_container_width=True)
    st.subheader("월별 강우량과 월말 지하수위 변화")
    st.caption("강우량: mm/월 (막대·왼쪽 축), 월말 평균 수두: m (선·오른쪽 축). "
               "지하수위는 실제 관측값이 아닌 MODFLOW 계산 결과입니다.")
    chosen_year = st.selectbox("그래프에 표시할 연차", list(range(1, len(monthly_df)//(12*5) + 1)))
    chosen_scenario = st.selectbox("강우량·수위 비교 시나리오", list(results))
    view = monthly_df[(monthly_df["연차"] == chosen_year) &
                      (monthly_df["시나리오"] == chosen_scenario)].copy()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=view["월"], y=view["월강우량 (mm)"],
                         name="월강우량 (mm)", marker_color="#7db8dd"), secondary_y=False)
    fig.add_trace(go.Scatter(x=view["월"], y=view["월말 평균 수두 (m)"],
                             mode="lines+markers", name="월말 평균 수두 (m)",
                             line=dict(color="#d47b39", width=3)), secondary_y=True)
    fig.update_xaxes(title_text="월", tickmode="linear", dtick=1)
    fig.update_yaxes(title_text="월강우량 (mm)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="월말 평균 수두 (m)", secondary_y=True)
    fig.update_layout(legend=dict(orientation="h"), height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(view[["월", "월강우량 (mm)", "월말 평균 수두 (m)",
                       "초기수두 대비 변화 (m)"]], use_container_width=True)
    st.download_button("월별 강우량·수두 CSV", monthly_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="yeongcheon_monthly_rain_head.csv")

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

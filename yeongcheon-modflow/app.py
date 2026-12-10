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
st.title("영천시 신녕면 월강우량–지하수위 분석")
st.info("지역: 경북 영천시 신녕면 · 기상 관측 참고지점: 영천(281). 현재 기상청 원본 월별 수치를 직접 확보하지 못해 아래 강우 패턴은 예시자료입니다. 지하수 수리상수도 개념모델 가정값입니다.")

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

# 지역별 데이터는 출처 및 상태를 명시한다. 값 확인 전에는 관측값으로 표시하지 않는다.
REGION = {
    "name": "경북 영천시 신녕면",
    "weather_station": "기상청 영천 ASOS (281)",
    "monthly_rain_mm": [25., 35., 55., 80., 100., 150., 230., 190., 80., 35., 15., 5.],
    "rain_source": "계절적 분포를 설명하기 위한 가정값 (관측자료 아님)",
    "hydraulic_k_m_day": 5.0,
    "specific_yield": 0.15,
    "recharge_ratio_pct": 15.0,
    "pumping_m3_day": 10000.0,
    "grid_m": 100,
}
st.markdown("### 지역 기본정보")
a, b, c = st.columns(3)
a.metric("적용 지역", "영천시 신녕면")
b.metric("강우 관측 기준지점", "영천 ASOS 281")
c.metric("자료 상태", "예시 강우·가정 수리상수")
st.caption("기상청에서는 영천(281)의 월별 강수량 조회·CSV 다운로드를 지원합니다. "
           "실제 월별 관측치를 확보하기 전까지는 모델의 지역 예측 정확성을 주장하지 않습니다.")
st.link_button("기상청 영천 강우량 자료 확인", "https://data.kma.go.kr/stcs/grnd/grndRnList.do")

st.markdown("### 모의조건 설정")
rain_delta = st.slider("기준 월강우량 변화율 (%)", min_value=-50, max_value=50, value=20, step=5,
                       help="1~12월의 월별 강우량에 동일 비율 적용. 예: +20%이면 모든 달의 강우량이 1.2배.")
years = st.selectbox("모의기간 (년)", [1, 3, 5, 10], index=1)
st.caption("수리전도도 5m/day, 비산출률 0.15, 함양률 15%, 총양수량 10,000m³/day, "
           "5km × 5km 단일 대수층 등은 별도 입력 없이 교육용 기본조건으로 고정합니다.")

baseline = np.array(REGION["monthly_rain_mm"], dtype=float)
changed = baseline * (1.0 + rain_delta / 100.0)
rain_table = pd.DataFrame({
    "월": [f"{i}월" for i in range(1, 13)],
    "기준 월강우량 (mm)": baseline,
    "변경 월강우량 (mm)": changed,
})
st.subheader("월별 강우량 입력 패턴")
st.dataframe(rain_table, hide_index=True, use_container_width=True)
st.plotly_chart(px.bar(rain_table, x="월", y=["기준 월강우량 (mm)", "변경 월강우량 (mm)"],
                       barmode="group", labels={"value": "월강우량 (mm)", "variable": "구분"}),
                use_container_width=True)
st.caption("입력한 12개월 패턴이 매년 반복됩니다. 강우의 지하수 함양 전환율은 가정값으로 고정합니다.")

if st.button("월별 지하수위 계산 실행", type="primary"):
    st.session_state.pop("rain_results", None)
    try:
        with st.spinner("MODFLOW 6 실제 계산: 기준 강우와 변경 강우 2개 모델"):
            exe = locate_mf6()
            base_result = calculate(
                exe, REGION["pumping_m3_day"], REGION["hydraulic_k_m_day"],
                REGION["specific_yield"], baseline, REGION["recharge_ratio_pct"],
                years, REGION["grid_m"]
            )
            modified_result = calculate(
                exe, REGION["pumping_m3_day"], REGION["hydraulic_k_m_day"],
                REGION["specific_yield"], changed, REGION["recharge_ratio_pct"],
                years, REGION["grid_m"]
            )
        st.session_state.rain_results = (base_result, modified_result, rain_delta, years, baseline, changed)
    except Exception as exc:
        st.error(f"MODFLOW 실행 실패: {exc}")
        st.caption("실패한 모의의 수위 결과를 임의로 생성하지 않습니다.")

if "rain_results" in st.session_state:
    base_result, modified_result, applied_change, run_years, base_rain, updated_rain = st.session_state.rain_results
    baseline_heads = base_result[1][:, 1:-1, 1:-1].mean(axis=(1, 2))
    modified_heads = modified_result[1][:, 1:-1, 1:-1].mean(axis=(1, 2))
    result = pd.DataFrame({
        "경과월": np.arange(1, len(baseline_heads) + 1),
        "연차": (np.arange(len(baseline_heads)) // 12) + 1,
        "월": (np.arange(len(baseline_heads)) % 12) + 1,
        "기준 월강우량 (mm)": np.tile(base_rain, run_years),
        "변경 월강우량 (mm)": np.tile(updated_rain, run_years),
        "기준 월말 평균수두 (m)": baseline_heads,
        "변경 월말 평균수두 (m)": modified_heads,
        "강우량 변경에 따른 수두차 (m)": modified_heads - baseline_heads,
    })
    st.subheader("월별 강우량과 월말 지하수위")
    year_to_show = st.selectbox("결과 확인 연차", list(range(1, run_years + 1)))
    view = result[result["연차"] == year_to_show]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=view["월"], y=view["변경 월강우량 (mm)"],
                         name="변경 월강우량 (mm)", marker_color="#75afe1"), secondary_y=False)
    fig.add_trace(go.Scatter(x=view["월"], y=view["기준 월말 평균수두 (m)"],
                             name="기준 월말 수두 (m)", mode="lines+markers",
                             line=dict(color="#d28752")), secondary_y=True)
    fig.add_trace(go.Scatter(x=view["월"], y=view["변경 월말 평균수두 (m)"],
                             name="변경 월말 수두 (m)", mode="lines+markers",
                             line=dict(color="#287f75")), secondary_y=True)
    fig.update_xaxes(title_text="월", dtick=1)
    fig.update_yaxes(title_text="월강우량 (mm)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="월말 평균수두 (m)", secondary_y=True)
    fig.update_layout(legend=dict(orientation="h"), height=440)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.metric("마지막 월 기준 강우 변화에 따른 평균 수두차",
              f'{result["강우량 변경에 따른 수두차 (m)"].iloc[-1]:+.3f} m')
    st.caption("수두는 모델 계산값이며 실측 지하수위가 아닙니다. 월강우와 수두의 시간차는 "
               "수리조건 및 모델 구성의 영향을 받습니다. 실제 불포화대 침투 지연은 직접 계산하지 않습니다.")
    st.write("최대 물수지 오차(기준/변경):",
             f"{base_result[2]:.3f}% / {modified_result[2]:.3f}%")
    st.download_button("월별 강우량·수두 결과 CSV 다운로드",
                       result.to_csv(index=False).encode("utf-8-sig"),
                       file_name="yeongcheon_monthly_simulation.csv")
else:
    st.info("강우량 변화율과 모의기간만 선택한 후 계산 실행을 누르세요.")

with st.expander("지역자료 출처 및 모델의 한계"):
    st.markdown("""
- 기상청 영천 ASOS 관측지점 번호 **281**: 실제 월강수량 조회 가능. 단, 현재 내장된 월강우 패턴은 예시값.
- 모의지역: 영천시 신녕면을 명칭상 적용한 5km × 5km 단순화 개념 대수층.
- 수리전도도, 비산출률, 함양률, 관정 위치 및 양수량: 모두 연구·교육용 가정값.
- 실제 관측수위에 대한 모형 보정·검증은 수행되지 않음.
- 강우량 변화율은 각 달에 동일하게 적용되고 월별 패턴은 매년 반복됨.
- 실제 MODFLOW 계산에 실패하면 결과를 표시하지 않음.
    """)

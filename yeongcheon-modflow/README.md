# 영천 신녕면 지하수 개념모델 웹앱

이 프로젝트는 영천의 실제 관측값으로 보정되지 않은 **교육용 MODFLOW 6 개념모델**입니다. 5×5km, 단일 자유면 대수층, 외곽 일정수두, 4개 가정 양수정을 사용합니다.

- 실행: `pip install -r requirements.txt` 후 `streamlit run app.py`.
- MODFLOW 6 실행파일이 없으면 앱에서 [FloPy 공식 get-modflow](https://flopy.readthedocs.io/en/master/md/get_modflow.html)를 통해 실행 시 자동 확보를 시도합니다. 네트워크/실행 권한 때문에 실패할 수 있습니다.
- Streamlit Community Cloud 설정: repository `hoomi0116-bit/waegwan-gw-app`, branch `yeongcheon-modflow`, main file `yeongcheon-modflow/app.py`.
- 최초 실행은 MODFLOW 설치 다운로드 때문에 느릴 수 있으며 공유 클라우드 자원 한계로 일부 시나리오가 실패할 수 있습니다.
- 양수량 30% 감소, 20% 감소, 기준, 20% 증가, 30% 증가 총 5개 시나리오.
- 결과는 실제 MODFLOW 실행에 성공했을 경우에만 표시합니다.
- 검증: Python 소스 작성, 클라우드 실구동 및 영천 관측값 기반 보정은 **미완료**.

출처: USGS MODFLOW 6; FloPy; Streamlit 공식 문서.

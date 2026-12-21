PRISM 합성 SMT 재검사 실험

시작하기
PRISM_review.html을 저장한 뒤 브라우저에서 엽니다. 인터넷 연결 없이 예제와 모델이 동작합니다.
예제 30장 또는 직접 고른 검사 사진을 열고 'AI 추천 순서'를 선택합니다. 직접 올리는 사진은
한 부품이 가운데 오도록 미리 자른 정사각형 이미지여야 합니다. 정상·불량·보류 판정은 CSV로 저장합니다.

작업자 비교
평가자는 시험 전 같은 판정 기준을 익힙니다. 서로 독립적으로 A와 B를 한 번씩 선택해 각
40장에 응답합니다. 각 평가자의 CSV를 따로 저장합니다. 소요시간은 이미지가 보인 뒤부터
버튼을 누를 때까지입니다. 중단 또는 화면 이탈이 발생하면 기록해 두세요. 포함된 코드로 집계합니다.
python work/prism2/human_results.py PRISM_A_reviews.csv PRISM_B_reviews.csv

재현 방법
Python 3.11 이상, numpy와 Pillow가 필요합니다. 보고서 PDF를 재생성할 경우에만
ReportLab과 맑은 고딕 Windows 폰트가 필요합니다. 아래 명령은 압축을 푼 상위 폴더에서 실행합니다.
1. 배포 데이터셋 사용: python work/prism2/import_release.py PRISM_SMT_100K_dataset.zip
   또는 동일 시드로 이미지 생성: python work/prism2/generate.py
2. python work/prism2/prepare.py
3. python work/prism2/train.py
4. python work/prism2/evaluate.py
5. python work/prism2/build_app.py
   선택적으로 node work/prism2/parity.js 로 브라우저·Python 추론 결과를 대조할 수 있습니다.
CPU 환경에서는 OPENBLAS_NUM_THREADS 환경변수를 prepare/evaluate에 1, train에 2로 두고 측정했습니다.

결과 파일
outputs/PRISM100K/results.json: 혼동행렬, 위치 지표, 순위 비교, PC 처리시간.
outputs/PRISM100K/test_predictions.csv: 독립 시험 세트 5,000장의 정답·예측 및 위치.
outputs/PRISM100K/training_history.json: 10개 에포크의 검증 점수.
outputs/PRISM100K/prism_weights.npz: 검증 결과로 선택한 8번째 에포크 가중치.
합성 이미지에 대한 연구 결과입니다. 실제 AI-Hub 원본 및 실제 사람의 응답 기록은 포함되지 않습니다.

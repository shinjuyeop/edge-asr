# 로컬 모델

모델 가중치·토큰·부속 파일은 Git으로 관리하지 않습니다. 이 디렉터리는 안내 문서 외 전체가 Git 제외됩니다. 기존 RP5 모델을 수정하지 말고 새 배포 경로에서 읽기용 경로 또는 심볼릭 링크로 참조하세요.

모델 배포처, 라이선스, 버전, 정밀도/양자화 및 파일 SHA-256은 로컬 실행 메타데이터에 남깁니다. Zipformer의 예상 파일명은 [기존 실험](../experiments/m1_zipformer/README.md)에 있습니다. [설치 스크립트](../install.sh)는 V1.3의 모델 파일 4개와 동작 확인용 WAV만 내려받아 [검증](../src/edge_asr/tools/data/studio_setup.py)합니다.

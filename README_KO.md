<div align="center">
  <h1>BPASDC</h1>
  <p><strong>적응형 시맨틱 이미지 통신</strong></p>
  <p>
    <a href="https://huggingface.co/sclee0724/BPASDC/tree/main">모델 가중치</a> ·
    <a href="README.md">English</a>
  </p>
</div>

## 프로젝트 소개

BPASDC는 무선 채널에서 이미지를 복원하고 분류합니다. 슬리머블 송수신기는 하나의 가중치로 여러 전송률과 모델 폭을 지원하고, SafeBO 제어기는 복원 품질과 분류 정확도 조건에 맞춰 전송률을 선택합니다. Sionna에서는 QAM과 코드북 기반 링크를 뉴럴 디매퍼로 평가할 수 있습니다.

## 시작하기

CUDA를 지원하는 PyTorch와 TorchVision을 설치한 환경에서 실행합니다.

```bash
git clone https://github.com/sclee0724/BPASDC.git
cd BPASDC
python -m pip install -r requirements.txt
python scripts/get_models.py
```

학습과 평가 명령은 [영문 README](README.md#run-experiments)에 있습니다.

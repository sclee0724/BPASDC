# 🧠 BPASDC

이 저장소는 **Bayesian Predictive and Adaptive Safe Deep Coding in Semantic Communications** 논문의 구현을 제공합니다. [IEEE Transactions on Wireless Communications, 2026](https://doi.org/10.1109/TWC.2026.3760008)

[English](README.md)

## 🔧 프로젝트 소개

BPASDC는 무선 채널 상태에 맞춰 이미지 전송률과 송수신 연산량을 조절합니다.

- **슬리머블 트랜시버**는 하나의 인코더·디코더 가중치로 여러 전송률과 모델 폭을 지원합니다.
- **베이시안 성능 예측기와 SafeBO 제어기**는 복원 품질, 분류 정확도, 지연의 예측 불확실성을 고려해 조건을 충족하는 낮은 전송률을 찾습니다.

## 📂 구현

- [**트랜시버 학습**](src/training) · 초기 가중치로 슬리머블 인코더와 디코더를 학습합니다.
- [**SafeBO 전송률 제어**](src/paper) · 정적 채널과 채널 변화 조건에서 전송률 탐색 및 reset/no-reset을 비교합니다.
- [**Sionna QAM**](src/sionna_qam) · 부호화 없는 16-QAM에서 APP과 뉴럴 디매퍼를 비교합니다.
- [**Sionna 코드북**](src/sionna_codebook) · AWGN과 느린 Rayleigh 페이딩에서 Q64·Q128·Q256을 평가합니다.

## 🤗 사전 학습 모델

초기 가중치, 선택 트랜시버, CIFAR-100 분류기, Sionna 가중치를 제공합니다. 저장소에서 `python scripts/get_models.py`를 실행하면 받을 수 있습니다. [Hugging Face 모델](https://huggingface.co/sclee0724/BPASDC/tree/main)

설치·실행 명령과 BibTeX는 [영문 README](README.md)에 있습니다.

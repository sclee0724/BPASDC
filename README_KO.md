# BPASDC

슬리머블 이미지 트랜시버와 SafeBO 전송률 탐색을 구현합니다. 채널 변화 시 reset/no-reset을 비교하고, Sionna의 QAM·뉴럴 디매퍼·Q64/Q128/Q256 코드북을 평가합니다.

[Hugging Face 가중치](https://huggingface.co/sclee0724/BPASDC/tree/main) · [실험 그림](figures/) · [설치 및 실험 명령](README.md)

저장소 루트에서 아래 명령으로 학습 초기 가중치, 선택 모델과 분류기를 받을 수 있습니다.

```bash
python -m pip install huggingface_hub
python scripts/get_models.py
```

# TensorPhys

RK4로 만든 N-body 데이터를 학습한 신경망 대리 모델. https://onecu-21.github.io/TensorPhys/

```
.venv/Scripts/python train.py        # 데이터 생성 + 학습 + web/public/weights.json 내보내기
node check.mjs                       # JS 추론/RK4가 Python과 같은지 확인
git push                             # main에 푸시하면 GitHub Pages로 배포 (web/public)
```

PyTorch는 CUDA 휠로 설치: `pip install torch --index-url https://download.pytorch.org/whl/cu130`, `pip install numpy`

## JSON 입출력

서버 API는 없고 추론은 브라우저에서 실행됨. 페이지의 입력창에 넣거나 `web/public/nbody.js`의 `predict(model, input)`를 호출.

```json
{ "bodies": [ {"m":1,"p":[-0.6,0],"v":[0,-0.6]}, {"m":1,"p":[0.6,0],"v":[0,0.6]} ],
  "steps": 100, "every": 20, "compare": true }
```

- bodies 2~8개, p/v는 2D 또는 3D, steps 1~2000 (1 step = 0.025)
- compare=true면 같은 조건의 RK4 결과(`rk4`)도 함께 반환
- G=1, softening 0.15. 정확도는 `metrics.json` 참고

## 벤치마크

- `bench.py`: 학습 방법 비교 → `bench/results.md`
- `sweep.py`: PairNet 크기 비교 → `bench/sweep.md`

중력 N-body에서는 AI 없는 수치해석(RK4 2회, Leapfrog 4회)이 모든 학습 모델보다 정확했음.

## 1B 모델

1.007B 파라미터 PairNet(`big.py`). 브라우저 배포가 불가능한 크기라 GitHub Release로 제공하며 `predict.py`로 실행.
5천 파라미터 배포 모델보다 정확도가 낮음.


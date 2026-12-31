// 픽셀 헤드 디코드 (고급 옵션, 선택) — VAE 디코더 대신 DiT의 마지막 층 특징에서 RGB를 바로 읽는다.
//
// 헤드(sorryhyun/anima-pixel-decoder ×1, 2,300만 파라미터 — export/export_pixel_head.py)는 마지막 샘플링 스텝의
//   · 특징 pixel_feat: DiT final_layer.linear의 입력 [1,1,H/2,W/2,2048] (onnx-tap.js가 DiT 그래프에 출력으로 붙인다)
//   · 그 스텝에 DiT가 받은 latent x_t
// 두 가지를 받아 [1,3,8H,8W] 그림을 낸다. DiT를 더 돌리지 않고, 샘플러가 낸 최종 latent는 쓰지 않는다.
// CFG면 두 갈래의 특징을 속도와 같은 식으로 합친다: f = f_u + g·(f_c − f_u) (특징 바로 뒤가 선형층이라 v_cfg와 정확히 맞는다).
//
// VAE와 견줘(2026-11-27 실측, Turbo 1024², RTX 5070 Ti): 디코드 0.86s → 0.07s, 생성 중 GPU 메모리 정점 10.3 → 5.9GB
// (VAE tail이 얹던 +3.4GB와 디코드 뒤 캐시에 남던 약 2GB가 없다). 화질은 VAE 대비 PSNR 28~35dB — 구도·색은 같고
// 레이스·망사·스크린톤 같은 가는 무늬가 뭉개진다(원본 해상도에서 선을 다듬는 층이 없는 구조).
// 헤드가 학습한 마지막 스텝 σ는 베이스 0.058~0.136과 0.5뿐이지만, Turbo 8스텝(σ 0.30)에서도 같은 수준으로 나온다.
// 얼룩을 줄인 헤드(실험, PATHS.pixelHeadDetile)는 같은 구조를 Turbo 8스텝 · 베이스 30스텝의 컬러 그림으로 추가 학습한 것이라 입출력이 같다(loader.js ensurePixelHead).
import { LAT_C } from "./constants.js";
import { disposeRun, disposeTensor, makeF16Tensor, ort } from "./ort.js";
import { sess } from "./sessions.js";

// pix: { fc, fu|null, dims, x } — 마지막 스텝의 조건·무조건 특징(Float32Array), 특징 dims, 그 스텝의 입력 latent(Float32Array, [C,H,W]).
// 반환은 vae.js decodeLatent와 같은 모양: { img: Float32Array(3·8H·8W) [-1,1], release() }. fc는 합친 값으로 덮어쓴다.
async function decodePixelHead(pix, cfg, H, W) {
  const f = pix.fc;
  if (pix.fu) {
    const u = pix.fu;
    for (let i = 0; i < f.length; i++) f[i] = u[i] + cfg * (f[i] - u[i]);
  }
  const feat = new ort.Tensor("float32", f, pix.dims),
    latent = makeF16Tensor(pix.x, [1, LAT_C, 1, H, W]); // DiT 입력과 같은 fp16 반올림
  let out;
  try {
    out = await sess.pixelHead.run({ feat, latent });
  } finally {
    disposeTensor(feat);
    disposeTensor(latent);
  }
  return {
    img: out[sess.pixelHead.outputNames[0]].data,
    release() {
      disposeRun(out);
    },
  };
}

export { decodePixelHead };

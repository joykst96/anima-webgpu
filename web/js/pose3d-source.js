// 3D 포즈 장면(pose3d.js)을 구도 제어의 조건 그림 재료로 만든다. 몸 자산(1.5MB)은 처음 쓸 때 받는다.
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { nextSeq } from "./control-map.js";
import { cachedFetch } from "./loader.js";
import { decodeOpenpose, makeRigs, renderScene, sceneFromKeypoints } from "./pose3d.js";

let rigs = null;
// 체형 이름 → Rig 함수 (rigFor.bodies = 체형 목록)
const loadRigs = () =>
  (rigs ??= (async () => {
    const r = await fetch(PATHS.lllite + "mhr_bodies.json");
    if (!r.ok) throw new Error($t("pose3dSource.bodyFileMissing"));
    return makeRigs(await r.json(), await cachedFetch(PATHS.lllite + "mhr_bodies.bin", () => {}, true));
  })().catch((e) => {
    rigs = null;
    throw e;
  }));

function sceneSource(scene, name = $t("pose3dSource.pose3dName")) {
  return { seq: nextSeq(), name, scene, map: async (kind, W, H) => renderScene(scene, W, H, await loadRigs()) };
}
// 그림 파일 → RGB 바이트
async function readRgb(file) {
  const bm = await createImageBitmap(file),
    { width: W, height: H } = bm,
    cx = new OffscreenCanvas(W, H).getContext("2d", { willReadFrequently: true });
  cx.drawImage(bm, 0, 0);
  bm.close();
  const px = cx.getImageData(0, 0, W, H).data,
    rgb = new Uint8Array(W * H * 3);
  for (let i = 0; i < W * H; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = px[i * 4 + c];
  return { rgb, W, H };
}
// OpenPose 그림 파일 → { people: 사람마다의 관절 18개, W, H }
async function openposeFile(file) {
  const { rgb, W, H } = await readRgb(file),
    people = decodeOpenpose(rgb, W, H);
  if (!people.length) throw new Error($t("pose3dSource.openposeNotFound"));
  return { people, W, H };
}
// 2D 관절 → 장면
const liftPeople = async (people, W, H, body) => sceneFromKeypoints(people, W, H, await loadRigs(), { body });

export { liftPeople, loadRigs, openposeFile, sceneSource };

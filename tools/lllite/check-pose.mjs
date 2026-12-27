// check_pose.py가 부른다: 같은 OpenPose 그림에서 관절 → 장면 → 렌더링을 해 결과를 파일로 남긴다.  node check-pose.mjs <자산 폴더> <작업 폴더>
import fs from "node:fs";
import * as P from "../../web/js/pose3d.js";
const [assets, dir] = process.argv.slice(2);
const rigFor = P.makeRigs(JSON.parse(fs.readFileSync(`${assets}/mhr_bodies.json`, "utf8")), new Uint8Array(fs.readFileSync(`${assets}/mhr_bodies.bin`)));
for (const c of JSON.parse(fs.readFileSync(`${dir}/cases.json`, "utf8"))) {
  const img = new Uint8Array(fs.readFileSync(`${dir}/${c.name}.op.rgb`));
  const t0 = performance.now();
  const people = P.decodeOpenpose(img, c.W, c.H);
  const t1 = performance.now();
  const state = P.sceneFromKeypoints(people, c.W, c.H, rigFor, { body: c.body });
  const t2 = performance.now();
  const out = P.renderScene(state, c.W, c.H, rigFor);
  const t3 = performance.now();
  fs.writeFileSync(`${dir}/${c.name}.js.rgb`, out);
  fs.writeFileSync(`${dir}/${c.name}.js.json`, JSON.stringify({ people, state, op: Buffer.from(P.drawOpenpose(c.kps, c.W, c.H)).equals(Buffer.from(img)), ms: [t1 - t0, t2 - t1, t3 - t2].map(Math.round) }));
}

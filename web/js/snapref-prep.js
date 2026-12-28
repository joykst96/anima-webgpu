// Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
// 참조 이미지(SnapRef)를 준비하는 동안의 진행 알림 — 화면은 page-ui.js가 anima:snapref-prep 이벤트로 그린다(그림 아래 바·문구, 상단 문구).
// 준비는 수십 초 걸리고(레퍼런스 패스용 세션 · 생성용 세션을 만든다) 생성 스텝이 아직 없어, 알리지 않으면 멈춘 것처럼 보인다.
// 큐는 한 장씩 돌므로 상태는 하나면 된다. detail: { kind, title, index, count, label, frac(전체), sub(지금 단계), note, startedAt } — 끝나면 null.
import { $t } from "./i18n.js";

let cur = null;
const emit = () => document.dispatchEvent(new CustomEvent("anima:snapref-prep", { detail: cur && { kind: cur.kind, title: TITLE[cur.kind], count: cur.steps.length, index: cur.i, label: cur.label, frac: overall(), sub: cur.f, note: cur.note, startedAt: cur.startedAt } }));
// 단계마다의 시간 비중(바의 폭). 2026-12-01 실측(인코딩 2.5초 · 세션 만들기 7~12초 · 패스 3~7초(첫 실행의 셰이더 준비 포함))을 어림한 값이라 정확할 필요는 없다.
const WEIGHT = { encode: 3, load: 7, pass: 5, restore: 8 };
const LABEL = { encode: $t("snaprefPrep.reading"), load: $t("snaprefPrep.loadingRefModel"), pass: $t("snaprefPrep.extracting"), restore: $t("snaprefPrep.loadingGenModel") };
const TITLE = { ref: $t("snaprefPrep.refTitle"), model: $t("snaprefPrep.modelTitle") };
function overall() {
  const w = cur.steps.map((s) => WEIGHT[s]),
    sum = (a) => a.reduce((x, y) => x + y, 0);
  return (sum(w.slice(0, Math.max(0, cur.i))) + (cur.i >= 0 ? w[cur.i] * cur.f : 0)) / sum(w);
}
// 화면이 한 번 그려지게 한다. 바로 뒤에 메인 스레드를 몇 초씩 막는 일(세션 만들기)이 오므로, 그 전에 문구가 나와야 한다.
// 탭이 가려져 있으면 프레임이 오지 않는다 → 50ms만 기다린다.
const nextPaint = () => new Promise((r) => {
  const t = setTimeout(r, 50);
  requestAnimationFrame(() => requestAnimationFrame(() => (clearTimeout(t), r())));
});

// steps: 앞으로 거칠 단계의 이름(WEIGHT의 키)을 순서대로. kind: 무엇을 준비하는가(TITLE의 키). 이미 준비 중이면 아무 일도 하지 않는다.
function beginPrep(steps, kind = "ref") {
  if (cur) return;
  cur = { kind, steps, i: -1, f: 0, label: "", note: "", startedAt: performance.now() };
}
// 다음 단계로. 남은 단계 가운데 이름이 key인 첫 번째로 건너뛴다(중간에 실패하면 '다시 올리기'로 바로 간다).
async function prepStep(key) {
  if (!cur) return;
  const i = cur.steps.indexOf(key, cur.i + 1);
  if (i < 0) return; // 이번에는 거치지 않는 단계
  Object.assign(cur, { i, label: LABEL[key], f: 0, note: "" });
  emit();
  await nextPaint();
}
// 지금 단계의 진행(0~1). note = 지금 하는 일(진행률을 알 수 없을 때, 예 "셰이더 준비 중").
async function prepProgress(f, note = "") {
  if (!cur || cur.i < 0) return;
  const changed = note !== cur.note;
  cur.f = Math.max(cur.f, Math.min(1, f || 0));
  cur.note = note;
  emit();
  if (changed) await nextPaint();
}
function endPrep() {
  if (!cur) return;
  cur = null;
  emit();
}
export { beginPrep, endPrep, nextPaint, prepProgress, prepStep };

// 와일드카드 화면: 왼쪽 열의 '와일드카드' 묶음(유저 아이디)과 그림 아래의 '펼친 프롬프트'
import { $ } from "./dom.js";
import { LIST_MESSAGES, WAKAAKA_API, getUser, setUser, userList } from "./wildcard.js";

// 보이는 그림(또는 지금 만드는 그림)의 펼친 프롬프트. 와일드카드를 쓰지 않은 그림이면 숨긴다.
function showExpanded(expanded) {
  $("wcResult").hidden = !expanded;
  if (!expanded) return;
  $("wcResultPos").textContent = expanded.prompt;
  $("wcResultNeg").textContent = expanded.negative;
  $("wcResultNegWrap").hidden = !expanded.negative;
}

let seq = 0;
async function refreshUser() {
  const user = getUser(),
    my = ++seq;
  $("nxWildcardSum").textContent = user || "";
  const stat = $("wcUserStat");
  stat.classList.remove("text-danger");
  if (!user) return void (stat.textContent = "");
  stat.textContent = "확인 중…";
  const { items, state } = await userList(user);
  if (my !== seq) return;
  const ok = state === "ok" || state === "stale";
  stat.classList.toggle("text-danger", !ok);
  stat.textContent = ok ? `와일드카드 ${items.length}개` : LIST_MESSAGES[state];
}

function initWildcardUI() {
  $("wcUserRow").hidden = $("wcRefHelp").hidden = $("wcPrivacy").hidden = !WAKAAKA_API;
  // "서버로 전송되지 않습니다" 안내(첫 화면 · 기기 정보)에 붙는 단서 — 와카아카를 쓰는 배포에서만 보인다
  for (const e of document.querySelectorAll(".wc-send-note")) e.hidden = !WAKAAKA_API;
  if (WAKAAKA_API) {
    const input = $("wcUser");
    input.value = getUser();
    $("nxWildcardSum").textContent = getUser();
    $("wcLink").href = WAKAAKA_API;
    input.addEventListener("change", () => {
      input.value = input.value.trim();
      setUser(input.value);
      refreshUser();
    });
    // 펼쳤을 때만 확인한다 — 와일드카드를 안 쓰는 방문자는 와카아카에 요청을 보내지 않는다
    const fold = $("nxWildcard");
    fold.addEventListener("toggle", () => fold.open && refreshUser());
  }
  $("btnWcCopy").onclick = async () => {
    const btn = $("btnWcCopy");
    try {
      await navigator.clipboard.writeText($("wcResultPos").textContent);
      btn.textContent = "복사됨";
    } catch {
      btn.textContent = "복사하지 못함";
    }
    setTimeout(() => (btn.textContent = "긍정 복사"), 1500);
  };
}

export { initWildcardUI, showExpanded };

// 화면 언어를 정해 <html lang>에 적는다. 문구는 js/i18n.js(스크립트)와 js/i18n-page.js(HTML)가 이 값을 보고 고른다.
// <head>에서 일반 스크립트로(모듈·defer·async 아님) 불러온다 — 첫 화면 전에 정해야 다른 언어가 잠깐 보이지 않는다.
//   순서: 주소의 ?lang=ko|en(기억한다) → 전에 고른 언어 → 브라우저 언어 목록에서 처음 맞는 것 → 영어
(function () {
  "use strict";
  var KEY = "anima:lang",
    SUPPORTED = ["ko", "en"],
    root = document.documentElement;
  function valid(v) {
    return SUPPORTED.indexOf(v) >= 0 ? v : null;
  }
  function read() {
    try {
      return valid(localStorage.getItem(KEY));
    } catch (e) {
      return null; // 저장소가 막혀 있으면 브라우저 언어를 따른다
    }
  }
  function write(v) {
    try {
      localStorage.setItem(KEY, v);
    } catch (e) {
      // 기억만 안 된다
    }
  }
  function fromBrowser() {
    var list = navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language || ""];
    for (var i = 0; i < list.length; i++) {
      var v = valid(String(list[i]).slice(0, 2).toLowerCase());
      if (v) return v;
    }
    return "en";
  }

  var asked = valid(new URLSearchParams(location.search).get("lang"));
  if (asked) write(asked);
  root.lang = asked || read() || fromBrowser();

  // HTML에 적힌 문구는 한국어다 — 다른 언어면 i18n-page.js가 바꿔 끼울 때까지 가린다(app.css). 못 불러와도 화면은 나오게 한다.
  if (root.lang !== "ko") {
    root.setAttribute("data-i18n-wait", "");
    setTimeout(function () {
      root.removeAttribute("data-i18n-wait");
    }, 4000);
  }

  window.siteLocale = {
    get: function () {
      return root.lang;
    },
    // 언어를 바꾼다. 문구는 모듈이 로드될 때 정해지는 것도 있어 페이지를 새로 연다.
    set: function (v) {
      if (!valid(v)) throw new TypeError('siteLocale.set: "ko" 또는 "en"만 받는다: ' + v);
      write(v);
      var u = new URL(location.href);
      if (!u.searchParams.has("lang")) return location.reload();
      u.searchParams.set("lang", v);
      location.replace(u);
    },
  };
})();

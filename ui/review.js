"use strict";
const $ = id => document.getElementById(id);
const epName = n => "EP " + String(n).padStart(3, "0");
const state = {items: [], active: null, frame: null, busy: false};
let toastTimer, frameTimer, frameRequest = 0, focused;

function toast(message, failed=false) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").classList.toggle("error", failed);
  $("toast").hidden = false;
  toastTimer = setTimeout(() => $("toast").hidden = true, failed ? 6200 : 2700);
}
async function api(url, options) {
  const response = await fetch(url, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "요청을 처리하지 못했습니다.");
  return value;
}
function ask(question, text, action) {
  $("question").textContent = question;
  $("explain").textContent = text;
  $("accept").textContent = action;
  $("confirm").showModal();
  $("back").focus();
  return new Promise(resolve => {
    $("confirm").returnValue = "";
    $("confirm").onclose = () => resolve($("confirm").returnValue === "ok");
  });
}
$("accept").onclick = () => $("confirm").close("ok");
$("back").onclick = () => $("confirm").close();
function dirty() {
  return state.active && state.frame !== state.active.proposed;
}
async function canLeave() {
  return !dirty() || await ask("선택을 저장하지 않고 이동할까요?",
    "이 구간에서 바꾼 선택만 취소됩니다.", "저장 없이 이동");
}
window.addEventListener("beforeunload", event => {
  if (dirty()) { event.preventDefault(); event.returnValue = ""; }
});
function navigate(item) {
  return async () => {
    if (!state.busy && state.active !== item && await canLeave()) show(item);
  };
}
function queueList() {
  const episodes = new Map();
  for (const item of state.items) {
    if (!episodes.has(item.ep)) episodes.set(item.ep, []);
    episodes.get(item.ep).push(item);
  }
  const done = state.total - state.items.length;
  $("progress").textContent = "확정 " + done + " / " + state.total + " 구간";
  $("meter").max = state.total || 1;
  $("meter").value = done;
  $("remaining").textContent = episodes.size + "편";
  $("pending").textContent = [
    state.codex_confirmed ? "Codex 확정  " + state.codex_confirmed + "구간" : "",
    state.codex_waiting ? "Codex 대기  " + state.codex_waiting + "구간" : "",
    "저장된 보상  " + state.exported.toLocaleString() + "개"
  ].filter(Boolean).join("\n");
  $("run").title = state.run;
  $("undo").hidden = !state.last;
  $("cycles").replaceChildren();
  $("queue").replaceChildren();
  for (const [ep, group] of episodes) {
    const current = state.active?.ep === ep;
    const b = document.createElement("button");
    const id = document.createElement("strong");
    id.textContent = epName(ep);
    id.className = "mono";
    const meta = document.createElement("small");
    meta.textContent = group.length + "구간";
    b.append(id, meta);
    b.setAttribute("aria-current", String(current));
    b.onclick = navigate(group[0]);
    $("queue").append(b);
    if (current) for (const item of group) {
      const button = document.createElement("button");
      button.textContent = "구간 " + item.cycle;
      button.setAttribute("aria-pressed", String(item === state.active));
      button.onclick = navigate(item);
      $("cycles").append(button);
    }
  }
  $("queue").querySelector('[aria-current="true"]')?.scrollIntoView({block:"nearest",inline:"nearest"});
}
function choose(frame) {
  state.frame = frame;
  $("selected").textContent = frame === null ? "없음" : "f" + frame;
  $("none").setAttribute("aria-pressed", String(frame === null));
  for (const tile of $("grid").children) {
    const on = Number(tile.dataset.frame) === frame;
    tile.classList.toggle("on", on);
    for (const b of tile.querySelectorAll(".photo,.toggle")) b.setAttribute("aria-pressed", String(on));
  }
}
// All visible opening cards share one relative frame. A strip contains both
// cameras for the entire loop, so playback and scrubbing need no network I/O.
const clips = new Map();
let playing = true, playTimer;
function paintClip(clip) {
  if (!clip.image) return;
  const offset = Math.max(clip.first, Math.min(clip.last, Number($("position").value)));
  if (clip.shown === offset) return;
  clip.shown = offset;
  const {canvas, image, clock, t} = clip;
  canvas.getContext("2d").drawImage(image, 0, (offset-clip.first)*canvas.height,
    canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
  clock.textContent = "f" + (t+offset) + (offset === 0 ? " · 열림" : " · " + (offset>0 ? "+" : "") + offset);
  clock.classList.toggle("opening", offset === 0);
}
function drawVisible() {
  clips.forEach(paintClip);
}
function setPlaying(enabled) {
  playing = enabled;
  $("play").textContent = playing ? "Ⅱ 일시정지" : "▶ 재생";
  clearInterval(playTimer);
  if (!enabled) return;
  playTimer = setInterval(() => {
    if (document.hidden || $("viewer").open || $("confirm").open || !state.active) return;
    const pos = Number($("position").value);
    $("position").value = pos === 5 ? -5 : pos + 1;
    drawVisible();
  }, 1000 / Number($("speed").value));
}
$("play").onclick = () => setPlaying(!playing);
$("speed").onchange = () => setPlaying(playing);
$("position").onpointerdown = () => setPlaying(false);
$("position").oninput = () => { setPlaying(false); drawVisible(); };
$("center").onclick = () => {
  setPlaying(false);
  $("position").value = 0;
  drawVisible();
};
// Only the active review interval is mounted. At most four clips in this dataset.
async function drawTile(item, event) {
  const t = event.frame_index;
  const tile = $("tile").content.firstElementChild.cloneNode(true);
  const label = "f" + t;
  tile.dataset.frame = t;
  tile.querySelector(".frame").textContent = label;
  tile.querySelector(".time").textContent = Math.floor(t/1800) + ":" +
    String(Math.floor(t/30)%60).padStart(2,"0") + "." + (t/30).toFixed(2).split(".")[1];
  tile.querySelector(".suggested").hidden = t !== item.proposed;
  const fmt = (x, unit) => x == null ? "—" : unit ? (x*100).toFixed(1) + " cm" : x.toFixed(3);
  tile.querySelector(".grip").textContent = fmt(event.grip_before);
  tile.querySelector(".after").textContent = fmt(event.min_after);
  tile.querySelector(".distance").textContent = fmt(event.distance_m, true);
  tile.querySelector(".retreat").textContent = fmt(event.retreat_m, true);
  for (const b of tile.querySelectorAll(".photo,.toggle")) {
    b.setAttribute("aria-label", label + " 삽입 선택");
    b.onclick = () => choose(t);
  }
  tile.querySelector(".inspect").setAttribute("aria-label", label + " 상세 보기");
  tile.querySelector(".inspect").onclick = () => openDetail(event);
  const clip = {canvas:tile.querySelector("canvas"), clock:tile.querySelector(".clock"), t,
    first:Math.max(-5,-t), last:Math.min(5,item.length-1-t)};
  clips.set(tile, clip);
  $("grid").append(tile);
  const img = new Image();
  img.src = "/api/clip/" + item.key + "/" + t;
  try {
    await img.decode();
    if (img.width !== 604 || img.height !== (clip.last-clip.first+1)*288) throw Error();
    clip.image = img;
    paintClip(clip);
    return true;
  } catch {
    clip.clock.textContent = "영상 로드 실패 · 새로고침하세요";
    clip.clock.classList.add("failed");
    return false;
  }
}
let screenId = 0;
async function show(item) {
  const seq = ++screenId;
  clips.clear();
  clearInterval(playTimer);
  $("position").value = 0;
  state.active = item;
  queueList();
  $("scroll").scrollTop = 0;
  $("empty").hidden = !!item;
  $("editor").hidden = !item;
  $("controls").hidden = !item;
  $("grid").replaceChildren();
  if (!item) {
    $("emptyTitle").textContent = state.codex_waiting ? "Codex가 판독 중입니다" : "모든 구간을 검토했습니다";
    $("emptyText").textContent = state.codex_waiting ? "새로고침하면 남은 검토 구간을 볼 수 있습니다." : "보상 " + state.exported.toLocaleString() + "개를 reward_steps.csv에 저장했습니다.";
    return;
  }
  $("ep").textContent = epName(item.ep);
  $("source").textContent = item.source;
  const explanation = {
    "파지 기준에 따라 프레임 변경": "파지 기준을 0.015에서 0.05로 바꾸면 선택되는 열림이 달라집니다.",
    "열림 뒤 재닫힘 관측 없음": "다시 닫히기 전에 영상이 끝나 빈손인지 확인해야 합니다.",
    "직전 닫힘 5프레임 미만": "열기 직전 닫힘이 5프레임 미만입니다. 실제로 다시 잡았는지 확인하세요.",
    "손 회수 신호와 불일치": "파지값과 손을 뺀 동작이 가리키는 삽입 시점이 다릅니다.",
    "근처에서 추가 열림": "다음 열림이 15cm 이내에서 일어났습니다. bobbin을 다시 잡았는지 확인하세요."
  };
  $("reason").textContent = item.reasons.map(reason => explanation[reason] ?? reason).join(" ");
  const vote = item.codex;
  $("model").hidden = !vote;
  if (vote) {
    const confidence = {high:"높음", medium:"보통", low:"낮음"}[vote.confidence];
    const verdict = vote.decision === "deposit" ? "f" + vote.frame :
      vote.decision === "no_deposit" ? "삽입 없음" : "판단 보류";
    const result = vote.status === "error" ? "판독 실패" : verdict + " · 확신도 " + confidence;
    const reason = vote.reason.replace(/\b([A-Z])\b/g, (letter) => {
      const frame = item.frames[letter.charCodeAt(0)-65];
      return frame === undefined ? letter : letter + "(f" + frame + ")";
    });
    const stage = vote.stage ? vote.stage + "차 · " : "";
    const hint = vote.status === "needs_detail" ? " · 정밀 판독 대기" : "";
    $("modelReason").textContent = stage + result + hint + "  ·  " + reason;
  }
  $("save").disabled = true;
  const loads = item.events.map(event => drawTile(item, event));
  choose(item.proposed);
  const loaded = await Promise.all(loads);
  if (seq !== screenId) return;
  setPlaying(playing);
  $("save").disabled = !loaded.every(Boolean);
}
function nextItem() {
  return state.items[(state.items.indexOf(state.active)+1) % state.items.length];
}
function applyQueue(data, stay) {
  Object.assign(state, data);
  show(state.items.find(x => x.key === stay) ?? state.items[0]);
}
async function requestQueue(post, stay) {
  if (state.busy) return;
  state.busy = true;
  $("workspace").inert = true;
  try {
    const data = post ? await api("/api/save", {
      method:"POST", headers:{"Content-Type":"application/json","X-Bobbin-Review":state.token},
      body:JSON.stringify({...post, revision:state.revision})
    }) : await api("/api/queue");
    applyQueue(data, stay);
    if (post) toast(post.undo ? "마지막 확정을 취소했습니다." :
      (post.frame === null ? "삽입 없음" : "f" + post.frame) + " 저장 완료");
  } catch (err) { toast(err.message, true); }
  finally { state.busy = false; $("workspace").inert = false; }
}
$("save").onclick = async () => {
  const frame = state.frame;
  if (frame === null && !await ask("이 구간에 삽입이 없었나요?",
      "이 구간의 보상을 0으로 확정합니다. 다른 구간의 보상은 유지됩니다.", "삽입 없음 확정")) return;
  requestQueue({key:state.active.key, frame, confirm_empty:frame===null}, nextItem()?.key);
};
$("undo").onclick = async () => {
  if (state.busy || !state.last || !await canLeave()) return;
  const [ep,cycle] = state.last.split("-");
  if (await ask("마지막 확정을 취소할까요?", epName(ep) + " 구간 " + cycle + "을 다시 검토합니다.", "취소 후 검토"))
    requestQueue({key:state.last, undo:true}, state.last);
};
$("skip").onclick = async () => {
  if (!await canLeave()) return;
  if (state.items.length === 1) toast("마지막 구간입니다. 저장하지 않고 보류합니다.");
  show(nextItem());
};
$("none").onclick = () => choose(null);
$("refresh").onclick = async () => {
  if (!state.busy && await canLeave()) requestQueue(null, state.active?.key);
};
function openDetail(event) {
  focused = event;
  const t = event.frame_index;
  $("viewTitle").textContent = epName(state.active.ep) + "  /  구간 " + state.active.cycle;
  $("range").min = Math.max(0,t-60);
  $("range").max = Math.min(t+60,state.active.length-1);
  $("viewHint").textContent = "보상은 열림 시점 f" + t + "에 기록됩니다.";
  $("viewToggle").textContent = "f" + t + " 선택";
  $("viewer").showModal();
  inspect(t);
}
function inspect(target, delay=0) {
  $("range").value = target;
  const t = +$("range").value;
  const delta = t - focused.frame_index;
  $("viewFrame").textContent = "f" + t;
  $("offset").textContent = delta ? (delta > 0 ? "+" : "") + (delta/30).toFixed(2) + "초" : "열림 시점";
  $("frameMessage").textContent = "불러오는 중";
  $("full").style.opacity = "0.2";
  clearTimeout(frameTimer);
  const seq = ++frameRequest;
  const path = "/api/context/" + state.active.key + "/" + t;
  frameTimer = setTimeout(async () => {
    const img = new Image();
    img.src = path;
    try {
      await img.decode();
      if (seq !== frameRequest) return;
      img.id = "full";
      img.alt = "정면과 오른손 카메라 f" + t;
      $("full").replaceWith(img);
      $("frameMessage").textContent = "";
    } catch {
      if (seq === frameRequest) $("frameMessage").textContent = "원본 프레임을 읽지 못했습니다.";
    }
  },delay);
}
$("range").oninput = () => inspect(+$("range").value, 100);
document.querySelectorAll("[data-step]").forEach(b => {
  b.onclick = () => inspect(+$("range").value + Number(b.dataset.step));
});
$("origin").onclick = () => inspect(focused.frame_index);
$("close").onclick = () => $("viewer").close();
$("viewer").onclose = () => {++frameRequest; clearTimeout(frameTimer); $("full").removeAttribute("src");};
$("viewToggle").onclick = () => { choose(focused.frame_index); $("viewer").close(); };
requestQueue();

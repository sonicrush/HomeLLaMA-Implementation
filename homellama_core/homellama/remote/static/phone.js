"use strict";
// The phone page. Each load gets a random conversation id (kept in memory only); who is speaking
// always comes from the voice on the Mac, so nothing about the person is stored on this phone.
// localStorage keeps only two page settings: sound on/off, and whether setup was shown here once.
(() => {
  const $ = (id) => document.getElementById(id);
  const chatId = randomId();
  const state = { ready: false, voice: false, waitingFor: null, busy: false, sentences: [], board: false };
  let sound = load("hl_sound", "on") !== "off";

  function randomId() {
    const a = new Uint8Array(16);
    crypto.getRandomValues(a);
    return Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  function load(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } }
  function save(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } }
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  const pretty = (name) => (name || "").replace(/_/g, " ");

  // ------------------------------------------------------------------ talking to the Mac
  async function api(method, path, body, wav) {
    const opts = { method, headers: { "X-Chat": chatId }, credentials: "same-origin" };
    if (wav) { opts.headers["Content-Type"] = "audio/wav"; opts.body = wav; }
    else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
    let r;
    try { r = await fetch(path, opts); }
    catch (e) { throw new Error("Can't reach the home. Check your connection; the Mac may be asleep or off."); }
    let data = {};
    try { data = await r.json(); } catch (e) { /* not JSON */ }
    if (r.status === 401) { setTimeout(() => location.reload(), 1500); throw new Error(data.error || "This link has expired."); }
    if (!r.ok) throw new Error(data.error || `The home answered with an error (${r.status}).`);
    return data;
  }

  // ------------------------------------------------------------------ microphone
  // Records with the Web Audio API and sends a 16 kHz 16-bit WAV, which Module 1 reads directly.
  const Mic = {
    stream: null, ctx: null, src: null, node: null, on: false, feed: null, finish: null, closeTimer: null,
    get open() { return !!(this.stream && this.stream.active); },
    async start() {
      clearTimeout(this.closeTimer);
      if (this.open) { await this.ctx.resume(); return; }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
        throw new Error("This browser can't record here. Open the link in Safari or Chrome.");
      this.stream = await navigator.mediaDevices.getUserMedia(
        { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.src = this.ctx.createMediaStreamSource(this.stream);
      this.node = this.ctx.createScriptProcessor(4096, 1, 1);
      this.node.onaudioprocess = (e) => { if (this.on && this.feed) this.feed(e.inputBuffer.getChannelData(0)); };
      this.src.connect(this.node);
      this.node.connect(this.ctx.destination);
      await this.ctx.resume();
    },
    // Resolves with {wav, seconds, spoke, why} when speech is followed by a pause, at `max`
    // seconds, on stop(), or (waitForSpeech) when nobody speaks for that long.
    record({ max = 12, waitForSpeech = 0 } = {}) {
      return new Promise((resolve) => {
        const sr = this.ctx.sampleRate, chunks = [];
        let t = 0, n = 0, loud = 0, quiet = 0, started = false, floor = null;
        this.finish = (why) => {
          if (!this.on) return;
          this.on = false;
          this.feed = null;
          resolve({ wav: encodeWav(chunks, sr), seconds: t, spoke: started, why });
          this.closeTimer = setTimeout(() => this.stop(), 90000);   // let go of the microphone when idle
        };
        this.feed = (d) => {
          chunks.push(new Float32Array(d));
          const dt = d.length / sr;
          t += dt; n += 1;
          let s = 0;
          for (let i = 0; i < d.length; i++) s += d[i] * d[i];
          const rms = Math.sqrt(s / d.length);
          if (n <= 3) floor = floor === null ? rms : Math.min(floor, rms);
          const thr = Math.max(0.012, (floor || 0) * 2.5);
          if (rms > thr) { loud += 1; quiet = 0; if (loud >= 2) started = true; }
          else { loud = 0; if (started) quiet += dt; }
          if (started && quiet > 1.2) this.finish("pause");
          else if (!started && waitForSpeech && t > waitForSpeech) this.finish("nothing");
          else if (t >= max) this.finish("max");
        };
        this.on = true;
      });
    },
    tap() { if (this.finish) this.finish("tap"); },
    stop() {
      if (this.on) return;
      if (this.stream) this.stream.getTracks().forEach((tr) => tr.stop());
      if (this.ctx) this.ctx.close().catch(() => {});
      this.stream = this.ctx = this.src = this.node = null;
    },
  };

  function encodeWav(chunks, sr) {
    let len = 0;
    for (const c of chunks) len += c.length;
    const all = new Float32Array(len);
    let o = 0;
    for (const c of chunks) { all.set(c, o); o += c.length; }
    const ratio = sr / 16000, outLen = Math.floor(len / ratio), pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const a = Math.floor(i * ratio), b = Math.min(len, Math.floor((i + 1) * ratio));
      let v = all[a];
      if (b > a + 1) { let s = 0; for (let j = a; j < b; j++) s += all[j]; v = s / (b - a); }
      pcm[i] = Math.max(-1, Math.min(1, v)) * 32767;
    }
    const h = new DataView(new ArrayBuffer(44));
    const str = (off, s) => { for (let i = 0; i < s.length; i++) h.setUint8(off + i, s.charCodeAt(i)); };
    str(0, "RIFF"); h.setUint32(4, 36 + pcm.byteLength, true); str(8, "WAVE"); str(12, "fmt ");
    h.setUint32(16, 16, true); h.setUint16(20, 1, true); h.setUint16(22, 1, true); h.setUint32(24, 16000, true);
    h.setUint32(28, 32000, true); h.setUint16(32, 2, true); h.setUint16(34, 16, true); str(36, "data");
    h.setUint32(40, pcm.byteLength, true);
    return new Blob([h.buffer, pcm.buffer], { type: "audio/wav" });
  }

  function micError(e) {
    if (e && (e.name === "NotAllowedError" || e.name === "SecurityError"))
      return "The microphone is blocked. Allow it for this site in your browser's settings, then try again.";
    if (e && e.name === "NotFoundError") return "No microphone was found on this device.";
    return (e && e.message) || "The microphone couldn't start.";
  }

  // ------------------------------------------------------------------ speaking
  let chosenVoice = null, unlocked = false;
  function pickVoice() {
    if (!window.speechSynthesis) return;
    const vs = speechSynthesis.getVoices();
    chosenVoice = vs.find((v) => /^en[-_](US|GB)/i.test(v.lang) && v.localService)
      || vs.find((v) => /^en/i.test(v.lang)) || null;
  }
  if (window.speechSynthesis) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }
  function unlockSpeech() {         // phones only speak after a tap has started speech once
    if (unlocked || !window.speechSynthesis) return;
    unlocked = true;
    const u = new SpeechSynthesisUtterance(" ");
    u.volume = 0;
    speechSynthesis.speak(u);
  }
  function speak(text) {
    return new Promise((done) => {
      if (!sound || !text || !window.speechSynthesis) return done();
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      if (chosenVoice) u.voice = chosenVoice;
      u.lang = chosenVoice ? chosenVoice.lang : "en-US";
      let over = false;
      const end = () => { if (!over) { over = true; done(); } };
      u.onend = end; u.onerror = end;
      setTimeout(end, 2000 + text.length * 85);
      speechSynthesis.speak(u);
    });
  }

  // ------------------------------------------------------------------ the conversation
  const chat = $("chat"), mic = $("mic"), input = $("text");

  function setMic(mode) {
    mic.classList.toggle("on", mode === "on");
    mic.classList.toggle("busy", mode === "busy");
    mic.setAttribute("aria-label", mode === "on" ? "Send what you said" : "Talk");
    mic.disabled = !state.voice || mode === "busy";
  }
  function status(text) { $("status-line").textContent = text || ""; }
  function scrollDown() { window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" }); }

  function clearChoices() { chat.querySelectorAll(".choices, .hint.live").forEach((n) => n.remove()); }

  function addSaid(heard) {
    if (!heard || !heard.transcript) return;
    const t = el("div", "turn said");
    t.appendChild(el("q", "", heard.transcript));
    let who;
    if (heard.typed) who = heard.user && heard.user !== "guest" ? `Typed as ${pretty(heard.user)}` : "Typed as a guest";
    else if (heard.taken_as) who = `${pretty(heard.taken_as)}, short answer`;
    else if (heard.recognised) who = `${pretty(heard.user)}, voice match ${Number(heard.score).toFixed(2)}`;
    else who = "Voice not recognised, so the guest profile";
    t.appendChild(el("span", "who", who));
    chat.appendChild(t);
  }

  function addError(text) {
    const r = el("div", "turn reply error");
    r.appendChild(el("p", "", text));
    chat.appendChild(r);
    scrollDown();
  }

  function addReply(out) {
    clearChoices();
    const r = el("div", "turn reply");
    const main = out.say || out.message || "Done.";
    r.appendChild(el("p", "", main));
    if (out.message && out.message !== main && !["awaiting", "confirm"].includes(out.state)) r.appendChild(el("p", "detail", out.message));
    if (out.cloud && out.cloud.suggestion) r.appendChild(el("p", "detail", `The cloud suggested: ${out.cloud.suggestion}`));
    const plan = out.plan && out.plan.actions;
    if (plan && plan.length && out.state === "awaiting") {
      const ul = el("ul", "steps");
      plan.forEach((a) => ul.appendChild(el("li", a.confirm ? "risky" : "", a.text)));
      r.appendChild(ul);
    }
    if (out.results && out.results.length) {
      const ul = el("ul", "steps");
      out.results.forEach((x) => {
        const bad = x.status === "error" || x.status === "skipped";
        const extra = bad || x.status === "answered" ? x.detail : x.status === "dry run" ? "dry run" : "";
        ul.appendChild(el("li", bad ? "failed" : "", [x.text || x.device, extra].filter(Boolean).join(": ")));
      });
      r.appendChild(ul);
    }
    (out.problems || []).forEach((p) => r.appendChild(el("p", "detail", typeof p === "string" ? p : JSON.stringify(p))));

    const choices = el("div", "choices");
    const add = (label, fn, primary) => {
      const b = el("button", primary ? "primary" : "", label);
      b.type = "button";
      b.addEventListener("click", () => { unlockSpeech(); fn(); });
      choices.appendChild(b);
    };
    if (out.expects === "decision") {
      const risky = !!(plan && plan.some((a) => a.confirm));
      if (!risky) add("Run it", () => decide("accept"), true);
      add("Ask the cloud", () => decide("cloud"));
      add("Cancel", () => decide("cancel"));
      r.appendChild(choices);
      r.appendChild(el("p", "hint live", risky
        ? "Approve with your voice: tap the microphone and say \u201cyes, I confirm that\u201d. Only the person who asked can approve it."
        : "Or say or type a change, like \u201cmake it 30%\u201d."));
    } else if (out.expects === "confirm") {
      add("Cancel", () => decide("cancel"));
      r.appendChild(choices);
      r.appendChild(el("p", "hint live", "Say \u201cyes\u201d out loud to confirm. Only the voice of the person who asked counts."));
    } else if (out.expects === "offer") {
      add("No thanks", () => typed("no"));
      r.appendChild(choices);
      r.appendChild(el("p", "hint live", out.offer && out.offer.placeholder
        ? `Say or type it, like \u201c${out.offer.placeholder}\u201d.` : "Say or type your answer."));
    } else if (out.new_voice && state.voice) {
      add("Set up my voice", openSetup);
      r.appendChild(choices);
    }
    chat.appendChild(r);
    scrollDown();
  }

  function setTypingAs(user) {
    const known = user && user !== "guest";
    $("as").textContent = known ? `Typing as ${pretty(user)}` : "Typing as a guest. Speak once and I'll know it's you.";
  }

  function setWaiting(w) {
    state.waitingFor = w || null;
    const confirm = state.waitingFor === "confirm";
    input.disabled = confirm;
    input.placeholder = confirm ? "Say yes out loud" : state.waitingFor === "decision"
      ? "Type a change or yes" : state.waitingFor === "offer" ? "Type your answer" : "Type a command";
  }

  async function run(request, label) {
    state.busy = true;
    setMic("busy");
    status(label);
    let out = null;
    try {
      out = await request();
      addSaid(out.heard);
      addReply(out);
      setTypingAs(out.typing_as);
      setWaiting(out.waiting_for);
      refreshBoard(true);
    } catch (e) {
      addError(e.message);
    } finally {
      state.busy = false;
      setMic("idle");
      status("");
    }
    if (out) {
      await speak(out.say);
      if (out.expects && sound && Mic.open && !state.busy) listen(true);
    }
  }

  async function listen(auto) {
    if (Mic.on) { Mic.tap(); return; }
    if (state.busy || !state.voice) return;
    unlockSpeech();
    if (window.speechSynthesis) speechSynthesis.cancel();
    try { await Mic.start(); } catch (e) { addError(micError(e)); return; }
    const answering = !!state.waitingFor;
    setMic("on");
    status(answering ? "Listening for your answer. Tap to send." : "Listening. Tap to send.");
    const rec = await Mic.record({ max: answering ? 7 : 12, waitForSpeech: auto ? 4 : 8 });
    setMic("idle");
    status("");
    if (!rec.spoke && !(rec.why === "tap" && rec.seconds > 0.6)) {
      status(auto ? "Tap the microphone to answer." : "I didn't hear anything. Tap and try again.");
      return;
    }
    await run(() => api("POST", "/api/voice", undefined, rec.wav), "Listening done. Thinking\u2026");
  }

  function typed(text) {
    text = (text || "").trim();
    if (!text || state.busy) return;
    run(() => api("POST", "/api/text", { text }), "Thinking\u2026");
  }

  function decide(decision) {
    if (state.busy) return;
    run(() => api("POST", "/api/decide", { decision }), decision === "cloud" ? "Asking the cloud\u2026" : "Working\u2026");
  }

  mic.addEventListener("click", () => listen(false));
  $("typed").addEventListener("submit", (e) => {
    e.preventDefault();
    unlockSpeech();
    const t = input.value;
    input.value = "";
    typed(t);
  });

  // ------------------------------------------------------------------ the board
  let boardTimer = null;
  async function refreshBoard(soon) {
    if (!state.ready || !state.board) return;
    if (soon) { setTimeout(() => refreshBoard(false), 700); return; }
    try { drawBoard(await api("GET", "/api/devices")); } catch (e) { /* the next poll tries again */ }
  }
  function ledText(d) {
    if (d.level === null) return "offline";
    const s = (d.state || "").split(",")[0];
    if (s === "locked" || s === "unlocked") return s;
    return d.level ? `${d.level}%` : "off";
  }
  function drawBoard(data) {
    const box = $("leds");
    box.textContent = "";
    let offline = 0;
    data.devices.forEach((d) => {
      const led = el("div", "led" + (d.level === null ? " away" : d.level > 0 ? " lit" : ""));
      led.style.setProperty("--glow", d.level ? Math.max(0.15, d.level / 100) : 0);
      led.appendChild(el("i"));
      led.appendChild(el("span", "", d.name.replace(/\s*\(.*?\)/, "").replace(/\s+(lights?|lock)$/i, "")));
      led.appendChild(el("small", "", ledText(d)));
      led.setAttribute("aria-label", `${d.name}: ${d.state}`);
      box.appendChild(led);
      if (d.level === null) offline += 1;
    });
    const note = $("board-note");
    const msg = !data.live ? "Dry run: the Mac isn't connected to Home Assistant, so nothing really switches."
      : offline === data.devices.length ? "The board isn't connected right now, so its lights can't change." : "";
    note.textContent = msg;
    note.hidden = !msg;
    $("board").hidden = false;
  }
  function pollBoard() {
    clearInterval(boardTimer);
    boardTimer = setInterval(() => { if (!document.hidden) refreshBoard(false); }, 4000);
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshBoard(false); });

  // ------------------------------------------------------------------ sound switch
  function showSound() {
    $("sound").setAttribute("aria-pressed", String(sound));
    $("sound-label").textContent = sound ? "Sound on" : "Sound off";
    $("sound").title = sound ? "Sound on: replies are read out" : "Sound off";
    $("sound-waves").style.display = sound ? "" : "none";
  }
  $("sound").addEventListener("click", () => {
    sound = !sound;
    save("hl_sound", sound ? "on" : "off");
    if (!sound && window.speechSynthesis) speechSynthesis.cancel();
    else unlockSpeech();
    showSound();
  });
  showSound();

  // ------------------------------------------------------------------ setting up a new person
  const setup = $("setup");
  let setupBusy = false;

  function openSetup() {
    if (!state.voice) { addError("Voice is off on the Mac right now, so setup can't record you."); return; }
    $("setup-name").hidden = false;
    $("setup-voice").hidden = true;
    $("setup-done").hidden = true;
    $("skip").hidden = false;
    $("name-error").textContent = "";
    $("name").value = "";
    setup.hidden = false;
    $("name").focus();
  }
  function closeSetup() {
    save("hl_setup_seen", "1");
    setup.hidden = true;
    if (Mic.on) Mic.tap();
  }
  function showSentence(out) {
    $("setup-name").hidden = true;
    $("setup-voice").hidden = false;
    $("voice-error").textContent = "";
    $("sentence").textContent = out.sentence;
    $("voice-count").textContent = `Sentence ${out.done + 1} of ${out.needed}` + (out.adding ? `, added to ${pretty(out.name)}'s voice` : "");
    $("progress").querySelectorAll("i").forEach((n, i) => n.classList.toggle("done", i < out.done));
    $("setup-status").textContent = "Tap the microphone, then read the sentence.";
  }

  $("name-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    unlockSpeech();
    $("name-error").textContent = "";
    try { showSentence(await api("POST", "/api/setup/name", { name: $("name").value })); }
    catch (err) { $("name-error").textContent = err.message; }
  });

  $("setup-mic").addEventListener("click", async () => {
    const b = $("setup-mic");
    if (Mic.on) { Mic.tap(); return; }
    if (setupBusy) return;
    try { await Mic.start(); } catch (err) { $("voice-error").textContent = micError(err); return; }
    $("voice-error").textContent = "";
    b.classList.add("on");
    $("setup-status").textContent = "Listening. Read the sentence, then pause.";
    const rec = await Mic.record({ max: 10, waitForSpeech: 7 });
    b.classList.remove("on");
    if (!rec.spoke && rec.why !== "tap") {
      $("setup-status").textContent = "I didn't hear anything. Tap and try again.";
      return;
    }
    setupBusy = true;
    b.classList.add("busy");
    $("setup-status").textContent = "Saving your voice\u2026";
    try {
      const out = await api("POST", "/api/setup/voice", undefined, rec.wav);
      if (out.finished) {
        $("setup-voice").hidden = true;
        $("setup-done").hidden = false;
        $("skip").hidden = true;
        $("done-title").textContent = `You're set, ${pretty(out.name)}`;
        setTypingAs(out.typing_as);
        save("hl_setup_seen", "1");
        speak(out.say);
      } else {
        showSentence(out);
      }
    } catch (err) {
      $("voice-error").textContent = err.message;
      $("setup-status").textContent = "Tap the microphone to try that sentence again.";
    } finally {
      setupBusy = false;
      b.classList.remove("busy");
    }
  });
  $("done-btn").addEventListener("click", closeSetup);
  $("skip").addEventListener("click", closeSetup);
  $("new-person").addEventListener("click", openSetup);

  // ------------------------------------------------------------------ start
  async function start() {
    let s;
    for (;;) {
      try { s = await api("GET", "/api/status"); } catch (e) { s = { ready: false, message: e.message }; }
      if (s.ready || s.error) break;
      $("hello").textContent = s.message || "Waking up the home\u2026";
      await new Promise((r) => setTimeout(r, 2500));
    }
    if (!s.ready) { $("hello").textContent = s.message; return; }
    Object.assign(state, { ready: true, voice: !!s.voice, sentences: s.setup_sentences || [], board: !!s.board });
    setTypingAs(s.typing_as);
    setWaiting(s.waiting_for);
    setMic("idle");
    const hello = $("hello");
    hello.textContent = "";
    if (state.voice) {
      hello.append("Tap the microphone and say a command, like ");
      hello.appendChild(el("strong", "", "\u201cturn on the kitchen lights\u201d"));
      hello.append(". You can type too.");
    } else {
      hello.textContent = s.voice_note ? `${s.voice_note} Type your commands instead.` : "Voice is off on the Mac, so type your commands.";
    }
    if (state.board) { refreshBoard(false); pollBoard(); }
    if (state.voice && load("hl_setup_seen", "") !== "1") openSetup();
  }
  start();
})();

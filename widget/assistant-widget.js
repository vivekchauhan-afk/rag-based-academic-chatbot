/*!
 * NIT Kurukshetra AI Assistant – embeddable website widget.
 *
 * Add to any page of the college website:
 *   <script src="https://ASSISTANT_HOST/widget/assistant-widget.js" defer></script>
 *
 * Optional attributes on the script tag:
 *   data-api="https://ASSISTANT_HOST"    backend origin (default: where this script was loaded from)
 *   data-title="NIT KKR Assistant"       header title
 *   data-target="#assistant"             render inline inside this element (no floating button)
 *   data-open="true"                     open the floating panel on page load
 *
 * Security: all text is HTML-escaped before rendering; only http(s) links are ever created; the UI
 * lives in a Shadow DOM so the host page's CSS and the widget's CSS cannot affect each other.
 */
(function () {
  "use strict";
  if (window.__nitkkrAssistant) return;
  window.__nitkkrAssistant = true;

  var script = document.currentScript || document.querySelector('script[src*="assistant-widget.js"]');
  var ds = (script && script.dataset) || {};
  var API = (ds.api || (script && script.src ? new URL(script.src, location.href).origin : location.origin)).replace(/\/+$/, "");
  var TITLE = ds.title || "NIT Kurukshetra Assistant";
  var TARGET = ds.target ? document.querySelector(ds.target) : null;
  var KEY = "nitkkr-assistant:v1:";
  var MAX_HISTORY = 12;

  // ------------------------------------------------------------------ helpers
  var store = {
    get: function (k) { try { return JSON.parse(localStorage.getItem(KEY + k)); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem(KEY + k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
    del: function (k) { try { localStorage.removeItem(KEY + k); } catch (e) { /* ignore */ } }
  };

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function safeUrl(u) {
    try {
      var x = new URL(String(u).replace(/&amp;/g, "&"));
      return x.protocol === "https:" || x.protocol === "http:" ? x.href : null;
    } catch (e) { return null; }
  }

  function el(tag, attrs, html) {
    var n = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) {
      if (k === "class") n.className = attrs[k];
      else if (k.indexOf("on") === 0) n.addEventListener(k.slice(2), attrs[k]);
      else n.setAttribute(k, attrs[k]);
    });
    if (html != null) n.innerHTML = html;
    return n;
  }

  function HttpError(status, detail) { this.status = status; this.detail = detail; }

  // -------------------------------------------------------- safe mini markdown
  function inline(t) {
    // `t` is already HTML-escaped.
    t = t.replace(/\[([^\]\n]{1,300})\]\((https?:[^)\s]+)\)/g, function (m, label, url) {
      var u = safeUrl(url);
      return u ? '<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer">' + label + "</a>" : label;
    });
    t = t.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, function (m, pre, url) {
      var u = safeUrl(url);
      return u ? pre + '<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer">' + url + "</a>" : m;
    });
    t = t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    t = t.replace(/`([^`]+)`/g, "<code>$1</code>");
    t = t.replace(/\[(\d{1,3})\]/g, '<sup class="cite">$1</sup>');
    return t;
  }

  function markdown(src) {
    var lines = esc(src).split(/\r?\n/), out = "", list = null, table = [];
    function closeList() { if (list) { out += "</" + list + ">"; list = null; } }
    function flushTable() {
      if (!table.length) return;
      var rows = table.filter(function (r) { return !/^\s*\|?\s*:?-{2,}/.test(r); });
      out += '<div class="tbl"><table>' + rows.map(function (r, i) {
        var cells = r.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|");
        var tag = i === 0 ? "th" : "td";
        return "<tr>" + cells.map(function (c) { return "<" + tag + ">" + inline(c.trim()) + "</" + tag + ">"; }).join("") + "</tr>";
      }).join("") + "</table></div>";
      table = [];
    }
    lines.forEach(function (raw) {
      var line = raw.replace(/\s+$/, ""), m;
      if (/^\s*\|.*\|\s*$/.test(line)) { closeList(); table.push(line); return; }
      flushTable();
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        if (list !== "ul") { closeList(); out += "<ul>"; list = "ul"; }
        out += "<li>" + inline(m[1]) + "</li>";
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        if (list !== "ol") { closeList(); out += "<ol>"; list = "ol"; }
        out += "<li>" + inline(m[1]) + "</li>";
      } else if ((m = line.match(/^#{1,4}\s+(.*)$/))) {
        closeList(); out += '<p class="h">' + inline(m[1]) + "</p>";
      } else if (!line.trim()) {
        closeList();
      } else {
        closeList(); out += "<p>" + inline(line) + "</p>";
      }
    });
    flushTable(); closeList();
    return out;
  }

  // ------------------------------------------------------------------- icons
  var I = {
    chat: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8a2.5 2.5 0 0 1-2.5 2.5H10l-4.2 3.4c-.6.5-1.8.1-1.8-.8V16a2 2 0 0 1 0-.1V5.5Z" fill="currentColor"/></svg>',
    close: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
    plus: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
    history: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.4-5.7M4 4v4h4M12 8v4l3 2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    send: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12 20 4l-6 16-2.5-6.5L4 12Z" fill="currentColor"/></svg>',
    stop: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor"/></svg>',
    download: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11m0 0-4.5-4.5M12 15l4.5-4.5M5 19h14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    link: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    up: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 11v9H4v-9h3Zm2 9h8.2a2 2 0 0 0 2-1.6l1.2-6A2 2 0 0 0 18.4 10H14l.8-4.2A1.5 1.5 0 0 0 12.3 4L9 10v10Z" fill="currentColor"/></svg>',
    down: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 13V4H4v9h3Zm2-9h8.2a2 2 0 0 1 2 1.6l1.2 6a2 2 0 0 1-2 2.4H14l.8 4.2a1.5 1.5 0 0 1-2.5 1.8L9 14V4Z" fill="currentColor"/></svg>',
    flag: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 21V4m0 0h11l-2 4 2 4H5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    copy: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2" fill="none" stroke="currentColor" stroke-width="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
    trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M10 11v6M14 11v6M7 7l1 12h8l1-12M9 7V4h6v3" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    spark: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" fill="currentColor"/></svg>'
  };

  var INTENT_LABEL = {
    download: "Looking for an official document",
    navigate: "Finding the official page",
    information: "Answering from official sources",
    calculator: "Doing the calculation"
  };
  var STAGES = ["Understanding", "Searching records", "Checking website", "Writing"];
  var REPORT_CATEGORIES = [
    ["wrong_answer", "The answer is wrong"],
    ["outdated_information", "The information is outdated"],
    ["broken_link", "A link does not work"],
    ["missing_information", "Important information is missing"],
    ["offensive_or_unsafe", "Offensive or unsafe"],
    ["other", "Something else"]
  ];
  var DOWN_REASONS = [["incorrect", "Incorrect"], ["outdated", "Outdated"], ["incomplete", "Incomplete"],
                      ["not_relevant", "Didn't answer"], ["broken_link", "Broken link"]];

  // -------------------------------------------------------------------- API
  function identity() {
    var id = store.get("identity");
    if (id && id.owner_id && id.signature) return Promise.resolve(id);
    return fetch(API + "/api/session", { method: "POST" }).then(function (r) {
      if (!r.ok) throw new HttpError(r.status, "session");
      return r.json();
    }).then(function (j) { store.set("identity", j); return j; });
  }

  function call(path, opts, retry) {
    opts = opts || {};
    return identity().then(function (id) {
      var headers = { "X-Owner-Id": id.owner_id, "X-Owner-Signature": id.signature };
      if (opts.body) headers["Content-Type"] = "application/json";
      return fetch(API + path, { method: opts.method || "GET", headers: headers, body: opts.body, signal: opts.signal });
    }).then(function (r) {
      if (r.status === 401 && retry !== false) { store.del("identity"); return call(path, opts, false); }
      return r;
    });
  }

  function getJson(path) {
    return fetch(API + path).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; });
  }

  function friendlyError(err) {
    if (err && err.name === "AbortError") return "Stopped.";
    var s = err && err.status;
    if (s === 429) return "You're asking very quickly. Please wait a minute and try again.";
    if (s === 413 || s === 422) return "That message is too long or not valid. Please shorten it and try again.";
    if (s >= 500) return "The assistant is having trouble right now. Please try again shortly.";
    if (!navigator.onLine) return "You appear to be offline. Check your connection and try again.";
    return "Could not reach the assistant. Please try again.";
  }

  // ------------------------------------------------------------------- state
  var state = {
    open: !!TARGET || ds.open === "true",
    conversationId: store.get("conversation"),
    turns: [],
    busy: false,
    controller: null
  };

  // --------------------------------------------------------------------- DOM
  var host = el("div", { id: "nitkkr-assistant-root" });
  (TARGET || document.body).appendChild(host);
  var root = host.attachShadow({ mode: "open" });
  var css = el("link", { rel: "stylesheet", href: API + "/widget/assistant-widget.css" });
  root.appendChild(css);

  var wrap = el("div", { class: "nk" + (TARGET ? " inline" : "") });
  wrap.style.visibility = "hidden"; // avoid a flash of unstyled widget before the stylesheet arrives
  css.addEventListener("load", function () { wrap.style.visibility = ""; });
  css.addEventListener("error", function () { host.remove(); });
  root.appendChild(wrap);

  var launcher = el("button", { class: "launcher", type: "button", "aria-label": "Open the NIT Kurukshetra assistant" },
    '<span class="ring"></span>' + I.chat);
  var nudge = el("div", { class: "nudge", role: "status" }, "Hi! Ask me about admissions, fees, exams or any official document.");

  var panel = el("section", { class: "panel", role: "dialog", "aria-label": TITLE, "aria-modal": "false" });
  panel.innerHTML =
    '<header class="hd">' +
      '<div class="brand"><div class="logo">NIT<br>KKR</div><div><div class="ttl"></div>' +
      '<div class="sub"><span class="dot"></span><span class="sub-t">Official information assistant</span></div></div></div>' +
      '<div class="acts">' +
        '<button type="button" class="ib" data-act="history" aria-label="Conversation history" title="Conversation history">' + I.history + "</button>" +
        '<button type="button" class="ib" data-act="new" aria-label="New chat" title="New chat">' + I.plus + "</button>" +
        (TARGET ? "" : '<button type="button" class="ib" data-act="close" aria-label="Close" title="Close">' + I.close + "</button>") +
      "</div>" +
    "</header>" +
    '<div class="drawer" hidden><div class="drawer-h">Your conversations</div><div class="drawer-l"></div>' +
      '<div class="drawer-f"><button type="button" class="lnk erase">Delete all my conversations and feedback</button></div></div>' +
    '<div class="msgs" aria-live="polite"></div>' +
    '<form class="comp"><textarea rows="1" maxlength="1500" aria-label="Your question" ' +
      'placeholder="Ask about admissions, fees, exams, hostels…"></textarea>' +
      '<button type="submit" class="send" aria-label="Send">' + I.send + "</button></form>" +
    '<div class="foot">Answers come from official NIT Kurukshetra sources · verify important dates on nitkkr.ac.in</div>';
  panel.querySelector(".ttl").textContent = TITLE;

  if (!TARGET) { wrap.appendChild(nudge); wrap.appendChild(launcher); }
  wrap.appendChild(panel);

  var msgs = panel.querySelector(".msgs");
  var form = panel.querySelector(".comp");
  var input = panel.querySelector("textarea");
  var sendBtn = panel.querySelector(".send");
  var drawer = panel.querySelector(".drawer");
  var subtitle = panel.querySelector(".sub-t");
  var dot = panel.querySelector(".dot");

  function setOpen(open) {
    state.open = open;
    wrap.classList.toggle("open", open);
    launcher.setAttribute("aria-expanded", String(open));
    if (open) {
      nudge.classList.remove("show");
      store.set("nudged", true);
      if (!msgs.childElementCount) showWelcome();
      setTimeout(function () { input.focus(); }, 180);
    }
  }

  launcher.addEventListener("click", function () { setOpen(!state.open); });
  panel.addEventListener("keydown", function (e) { if (e.key === "Escape" && !TARGET) { setOpen(false); launcher.focus(); } });
  panel.querySelector(".acts").addEventListener("click", function (e) {
    var b = e.target.closest("button"); if (!b) return;
    var act = b.getAttribute("data-act");
    if (act === "close") setOpen(false);
    if (act === "new") newChat();
    if (act === "history") toggleDrawer();
  });

  input.addEventListener("input", autosize);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit ? form.requestSubmit() : submit(); }
  });
  form.addEventListener("submit", function (e) { e.preventDefault(); submit(); });

  function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 132) + "px"; }
  function scrollDown(smooth) { msgs.scrollTo({ top: msgs.scrollHeight, behavior: smooth ? "smooth" : "auto" }); }

  // ------------------------------------------------------------------ welcome
  function showWelcome() {
    msgs.innerHTML = "";
    var w = el("div", { class: "welcome" });
    w.innerHTML =
      '<div class="wave">👋</div><h2>Hello! How can I help?</h2>' +
      "<p>I answer from official NIT Kurukshetra documents and can find PDFs, forms and pages for you.</p>" +
      '<div class="chips" aria-label="Frequently asked"></div>' +
      '<div class="news" hidden><div class="news-h">' + I.spark + " What's new on the website</div><ul></ul></div>";
    msgs.appendChild(w);
    var chips = w.querySelector(".chips");
    getJson("/api/quick-questions").then(function (j) {
      var qs = (j && j.quick_questions) || ["Academic Calendar", "Hostel Fees", "Placement Policy", "Admission Process"];
      qs.slice(0, 8).forEach(function (q, i) {
        var c = el("button", { type: "button", class: "chip" });
        c.style.animationDelay = i * 45 + "ms"; // CSSOM, not a style attribute: allowed by strict CSPs
        c.textContent = q;
        c.addEventListener("click", function () { ask(q); });
        chips.appendChild(c);
      });
    });
    getJson("/api/updates?limit=3").then(function (j) {
      var items = (j && j.updates) || [];
      if (!items.length) return;
      var box = w.querySelector(".news"), ul = box.querySelector("ul");
      items.forEach(function (u) {
        var href = safeUrl(u.url); if (!href) return;
        var li = el("li");
        var a = el("a", { href: href, target: "_blank", rel: "noopener noreferrer" });
        a.textContent = u.title;
        li.appendChild(a);
        if (u.kind === "new") li.appendChild(el("span", { class: "tag" }, "New"));
        ul.appendChild(li);
      });
      box.hidden = false;
    });
  }

  function checkHealth() {
    getJson("/health").then(function (h) {
      var ok = h && h.status === "ok";
      dot.classList.toggle("bad", !h);
      dot.classList.toggle("warn", !!h && !ok);
      if (h && h.last_updated) {
        var d = new Date(h.last_updated);
        if (!isNaN(d)) subtitle.textContent = "Official information · updated " + d.toLocaleDateString();
      }
    });
  }

  // ------------------------------------------------------------- conversation
  function newChat() {
    if (state.controller) state.controller.abort();
    state.conversationId = null; store.del("conversation");
    state.turns = [];
    drawer.hidden = true;
    showWelcome();
    input.focus();
  }

  // Privacy: a visitor can erase everything stored under their anonymous identity.
  panel.querySelector(".erase").addEventListener("click", function () {
    if (!window.confirm("Delete all your conversations, feedback and reports? This cannot be undone.")) return;
    call("/api/me/data", { method: "DELETE" }).then(function (r) {
      if (!r.ok) throw new HttpError(r.status);
      store.del("identity");
      newChat();
      toast("Your data has been deleted.");
    }).catch(function () { toast("Could not delete your data. Please try again."); });
  });

  function toggleDrawer() {
    if (!drawer.hidden) { drawer.hidden = true; return; }
    drawer.hidden = false;
    var list = drawer.querySelector(".drawer-l");
    list.innerHTML = '<div class="muted">Loading…</div>';
    call("/api/conversations").then(function (r) { return r.ok ? r.json() : []; }).then(function (rows) {
      list.innerHTML = "";
      if (!rows.length) { list.innerHTML = '<div class="muted">No conversations yet.</div>'; return; }
      rows.forEach(function (c) {
        var row = el("div", { class: "conv" + (c.id === state.conversationId ? " active" : "") });
        var open = el("button", { type: "button", class: "conv-t" });
        open.textContent = c.title;
        open.addEventListener("click", function () { loadConversation(c.id); });
        var del = el("button", { type: "button", class: "ib sm", "aria-label": "Delete conversation", title: "Delete" }, I.trash);
        del.addEventListener("click", function () {
          call("/api/conversations/" + encodeURIComponent(c.id), { method: "DELETE" }).then(function () {
            row.classList.add("gone");
            setTimeout(function () { row.remove(); }, 220);
            if (c.id === state.conversationId) newChat();
          });
        });
        row.appendChild(open); row.appendChild(del);
        list.appendChild(row);
      });
    }).catch(function () { list.innerHTML = '<div class="muted">Could not load conversations.</div>'; });
  }

  function loadConversation(id) {
    drawer.hidden = true;
    msgs.innerHTML = "";
    call("/api/conversations/" + encodeURIComponent(id) + "/messages").then(function (r) {
      if (!r.ok) throw new HttpError(r.status);
      return r.json();
    }).then(function (rows) {
      state.conversationId = id; store.set("conversation", id);
      state.turns = [];
      rows.forEach(function (m) {
        if (m.role === "user") addUser(m.content, true);
        else {
          var payload = m.payload && m.payload.answer ? m.payload : { answer: m.content };
          renderAnswer(addAssistant(true), payload, m.id, m.feedback_rating);
        }
        state.turns.push({ role: m.role, content: m.content });
      });
      scrollDown(false);
    }).catch(function () { showWelcome(); });
  }

  function addUser(text, instant) {
    var b = el("div", { class: "row me" + (instant ? " instant" : "") });
    var bubble = el("div", { class: "bubble" });
    bubble.textContent = text;
    b.appendChild(bubble);
    msgs.appendChild(b);
    return b;
  }

  function addAssistant(instant) {
    var row = el("div", { class: "row bot" + (instant ? " instant" : "") });
    row.innerHTML = '<div class="av">' + I.spark + '</div><div class="card"><div class="intent" hidden></div>' +
      '<div class="think"><span class="dots"><i></i><i></i><i></i></span><span class="stage">Understanding your question…</span>' +
      '<div class="steps">' + STAGES.map(function (s) { return "<span>" + s + "</span>"; }).join("") + "</div>" +
      '<div class="skel"><i></i><i></i><i></i></div></div><div class="body"></div><div class="extras"></div></div>';
    msgs.appendChild(row);
    return row;
  }

  function setStage(row, text) {
    var t = text.toLowerCase(), step = 0;
    if (/official documents|records/.test(t)) step = 1;
    if (/website|page|more information|document to download/.test(t)) step = 2;
    if (/writing/.test(t)) step = 3;
    row.querySelector(".stage").textContent = text;
    var spans = row.querySelectorAll(".steps span");
    for (var i = 0; i < spans.length; i++) {
      spans[i].className = i < step ? "done" : i === step ? "on" : "";
    }
  }

  function setIntent(row, intent) {
    var label = INTENT_LABEL[intent];
    if (!label) return;
    var chip = row.querySelector(".intent");
    chip.textContent = label;
    chip.className = "intent i-" + intent;
    chip.hidden = false;
  }

  function renderAnswer(row, resp, messageId, savedRating) {
    var think = row.querySelector(".think");
    if (think) think.remove();
    if (resp.intent) setIntent(row, resp.intent);
    row.querySelector(".body").innerHTML = markdown(resp.answer || "");
    var ex = row.querySelector(".extras");
    ex.innerHTML = "";

    if (resp.blocked) ex.appendChild(el("div", { class: "note" }, "This request can’t be answered here."));
    if (resp.pii_redacted) ex.appendChild(el("div", { class: "note" }, "Personal details in your message were hidden for privacy."));

    (resp.downloads || []).forEach(function (d) {
      var href = safeUrl(d.url); if (!href) return;
      var a = el("a", { class: "att dl", href: href, target: "_blank", rel: "noopener noreferrer" });
      a.innerHTML = '<span class="att-i">' + I.download + '</span><span class="att-t"></span><span class="att-k">PDF</span>';
      a.querySelector(".att-t").textContent = d.title || d.filename;
      ex.appendChild(a);
    });
    (resp.navigation || []).forEach(function (n) {
      var href = safeUrl(n.url); if (!href) return;
      var a = el("a", { class: "att nav", href: href, target: "_blank", rel: "noopener noreferrer" });
      a.innerHTML = '<span class="att-i">' + I.link + '</span><span class="att-t"></span><span class="att-k">Page</span>';
      a.querySelector(".att-t").textContent = n.title + (n.parent_title ? " · " + n.parent_title : "");
      ex.appendChild(a);
    });

    var sources = resp.sources || [];
    if (sources.length) {
      var det = el("details", { class: "srcs" });
      det.appendChild(el("summary", null, "Sources (" + sources.length + ")"));
      sources.forEach(function (s, i) {
        var item = el("div", { class: "src" });
        var head = el("div", { class: "src-h" });
        var num = s.citation || i + 1;
        var href = safeUrl(s.url);
        var titleNode = href ? el("a", { href: href, target: "_blank", rel: "noopener noreferrer" }) : el("span");
        titleNode.textContent = s.title || s.source;
        head.appendChild(el("sup", { class: "cite" }, esc(String(num))));
        head.appendChild(titleNode);
        var meta = [s.doc_date, s.page !== "" && s.page != null ? "page " + s.page : "", s.origin === "web" ? "live website" : ""]
          .filter(Boolean).join(" · ");
        if (meta) head.appendChild(el("small", null, esc(meta)));
        item.appendChild(head);
        if (s.snippet) { var p = el("p"); p.textContent = s.snippet; item.appendChild(p); }
        det.appendChild(item);
      });
      ex.appendChild(det);
    }

    if (messageId) ex.appendChild(actionsBar(row, messageId, savedRating, resp.answer || ""));
  }

  function actionsBar(row, messageId, savedRating, answerText) {
    var bar = el("div", { class: "acts2" });
    bar.innerHTML =
      '<span class="ask">Did this answer your question?</span>' +
      '<button type="button" class="ib sm up" aria-label="Yes, helpful">' + I.up + "</button>" +
      '<button type="button" class="ib sm down" aria-label="No, not helpful">' + I.down + "</button>" +
      '<button type="button" class="ib sm copy" aria-label="Copy answer" title="Copy">' + I.copy + "</button>" +
      '<button type="button" class="ib sm flag" aria-label="Report a problem" title="Report a problem">' + I.flag + "</button>";
    var up = bar.querySelector(".up"), down = bar.querySelector(".down");
    function mark(r) { up.classList.toggle("sel", r === "up"); down.classList.toggle("sel", r === "down"); }
    mark(savedRating);

    function send(rating, reason, comment) {
      return call("/api/feedback", { method: "POST", body: JSON.stringify({ message_id: messageId, rating: rating, reason: reason || "", comment: comment || "" }) })
        .then(function (r) { if (!r.ok) throw new HttpError(r.status); });
    }
    up.addEventListener("click", function () {
      mark("up"); burst(up);
      send("up").then(function () { toast("Thanks for the feedback!"); }).catch(function () { toast("Could not save feedback."); });
    });
    down.addEventListener("click", function () {
      mark("down");
      send("down").catch(function () { /* details form still lets them retry */ });
      openForm(row, "reason");
    });
    bar.querySelector(".copy").addEventListener("click", function () {
      (navigator.clipboard ? navigator.clipboard.writeText(answerText) : Promise.reject()).then(function () { toast("Answer copied"); }, function () { toast("Copy not available"); });
    });
    bar.querySelector(".flag").addEventListener("click", function () { openForm(row, "report"); });

    function openForm(r, kind) {
      var existing = r.querySelector(".fb");
      if (existing) existing.remove();
      var f = el("form", { class: "fb" });
      if (kind === "reason") {
        f.innerHTML = '<div class="fb-h">What went wrong?</div><div class="chips small">' +
          DOWN_REASONS.map(function (x) { return '<button type="button" class="chip" data-v="' + x[0] + '">' + x[1] + "</button>"; }).join("") +
          '</div><textarea rows="2" maxlength="1000" placeholder="Optional details (no personal information please)"></textarea>' +
          '<div class="fb-a"><button type="button" class="lnk cancel">Cancel</button><button type="submit" class="btn">Send</button></div>';
        var chosen = "";
        f.querySelectorAll(".chip").forEach(function (c) {
          c.addEventListener("click", function () {
            f.querySelectorAll(".chip").forEach(function (x) { x.classList.remove("sel"); });
            c.classList.add("sel"); chosen = c.getAttribute("data-v");
          });
        });
        f.addEventListener("submit", function (e) {
          e.preventDefault();
          send("down", chosen, f.querySelector("textarea").value.trim())
            .then(function () { f.remove(); toast("Thanks, we will review this answer."); })
            .catch(function () { toast("Could not save. Please try again."); });
        });
      } else {
        f.innerHTML = '<div class="fb-h">Report a problem with this answer</div><select aria-label="Problem type">' +
          REPORT_CATEGORIES.map(function (x) { return '<option value="' + x[0] + '">' + x[1] + "</option>"; }).join("") +
          '</select><textarea rows="3" maxlength="1500" placeholder="Describe the problem (at least 10 characters). Please do not include personal details."></textarea>' +
          '<div class="fb-a"><button type="button" class="lnk cancel">Cancel</button><button type="submit" class="btn">Submit report</button></div>';
        f.addEventListener("submit", function (e) {
          e.preventDefault();
          var text = f.querySelector("textarea").value.trim();
          if (text.length < 10) { toast("Please describe the problem in at least 10 characters."); return; }
          call("/api/reports", { method: "POST", body: JSON.stringify({ message_id: messageId, category: f.querySelector("select").value, description: text }) })
            .then(function (r) { if (!r.ok) throw new HttpError(r.status); return r.json(); })
            .then(function (j) { f.remove(); toast("Report #" + j.id + " received. Thank you!"); })
            .catch(function () { toast("Could not submit the report. Please try again."); });
        });
      }
      f.querySelector(".cancel").addEventListener("click", function () { f.remove(); });
      r.querySelector(".card").appendChild(f);
      scrollDown(true);
    }
    return bar;
  }

  function burst(btn) {
    btn.classList.remove("pop"); void btn.offsetWidth; btn.classList.add("pop");
  }

  var toastTimer;
  function toast(text) {
    var t = root.querySelector(".toast") || wrap.appendChild(el("div", { class: "toast", role: "status" }));
    t.textContent = text;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove("show"); }, 2600);
  }

  // ------------------------------------------------------------------- asking
  function setBusy(busy) {
    state.busy = busy;
    sendBtn.innerHTML = busy ? I.stop : I.send;
    sendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
    sendBtn.classList.toggle("busy", busy);
  }

  function submit() {
    if (state.busy) { if (state.controller) state.controller.abort(); return; }
    var q = input.value.trim();
    if (!q) return;
    input.value = ""; autosize();
    ask(q);
  }

  function ask(question) {
    if (state.busy) return;
    var welcome = msgs.querySelector(".welcome");
    if (welcome) welcome.remove();
    drawer.hidden = true;
    addUser(question);
    var row = addAssistant();
    scrollDown(true);
    setBusy(true);

    var controller = new AbortController();
    state.controller = controller;
    var text = "", final = null, frame = 0;
    var body = row.querySelector(".body");

    function paint() {
      frame = 0;
      body.innerHTML = markdown(text) + '<span class="caret"></span>';
      scrollDown(false);
    }

    function onEvent(ev) {
      if (ev.type === "status") setStage(row, ev.text || "");
      else if (ev.type === "intent") setIntent(row, ev.intent);
      else if (ev.type === "token") {
        var think = row.querySelector(".think"); if (think) think.remove();
        text += ev.text || "";
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (ev.type === "replace") { text = ev.text || ""; if (!frame) frame = requestAnimationFrame(paint); }
      else if (ev.type === "final") final = ev.response;
      else if (ev.type === "error") throw new HttpError(500, ev.detail);
    }

    var history = state.turns.slice(-MAX_HISTORY);
    call("/api/chat/stream", {
      method: "POST",
      signal: controller.signal,
      body: JSON.stringify({ question: question, history: history, conversation_id: state.conversationId })
    }).then(function (r) {
      if (!r.ok) throw new HttpError(r.status);
      var reader = r.body.getReader(), dec = new TextDecoder(), buf = "";
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) return;
          buf += dec.decode(res.value, { stream: true });
          var i;
          while ((i = buf.indexOf("\n")) >= 0) {
            var line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
            if (line) onEvent(JSON.parse(line));
          }
          return pump();
        });
      }
      return pump();
    }).then(function () {
      if (frame) cancelAnimationFrame(frame);
      if (!final) throw new HttpError(500);
      if (final.conversation_id) { state.conversationId = final.conversation_id; store.set("conversation", final.conversation_id); }
      renderAnswer(row, final, final.message_id);
      state.turns.push({ role: "user", content: question }, { role: "assistant", content: final.answer });
    }).catch(function (err) {
      if (frame) cancelAnimationFrame(frame);
      var think = row.querySelector(".think"); if (think) think.remove();
      var msg = friendlyError(err);
      row.querySelector(".body").innerHTML = (text ? markdown(text) : "") + '<div class="err"></div>';
      row.querySelector(".err").textContent = msg;
      if (!(err && err.name === "AbortError")) {
        var retry = el("button", { type: "button", class: "btn ghost" }, "Try again");
        retry.addEventListener("click", function () { row.remove(); msgs.lastElementChild && msgs.lastElementChild.classList.contains("me") && msgs.lastElementChild.remove(); ask(question); });
        row.querySelector(".extras").appendChild(retry);
      }
    }).then(function () {
      setBusy(false);
      state.controller = null;
      scrollDown(true);
    });
  }

  // -------------------------------------------------------------------- start
  checkHealth();
  if (state.open) setOpen(true);
  if (state.conversationId) loadConversation(state.conversationId);
  if (!TARGET && !state.open && !store.get("nudged")) {
    setTimeout(function () { if (!state.open) nudge.classList.add("show"); }, 3500);
    setTimeout(function () { nudge.classList.remove("show"); }, 12000);
  }
  nudge.addEventListener("click", function () { setOpen(true); });

  window.NITKKRAssistant = { open: function () { setOpen(true); }, close: function () { setOpen(false); }, ask: function (q) { setOpen(true); ask(String(q)); } };
})();

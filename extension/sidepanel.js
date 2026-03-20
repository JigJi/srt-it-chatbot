const API_BASE = "";
const API_URL = API_BASE + "/api/chat/stream";
const LOGIN_URL = API_BASE + "/api/login";

// DOM elements
const loginContainer = document.getElementById("loginContainer");
const chatContainer = document.getElementById("chatContainer");
const loginForm = document.getElementById("loginForm");
const loginUsername = document.getElementById("loginUsername");
const loginPassword = document.getElementById("loginPassword");
const loginBtn = document.getElementById("loginBtn");
const loginError = document.getElementById("loginError");
const logoutBtn = document.getElementById("logoutBtn");
const newChatBtn = document.getElementById("newChatBtn");
const chatMessages = document.getElementById("chatMessages");
const welcomeScreen = document.getElementById("welcomeScreen");
const userInput = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");

// Sidebar DOM elements
const sidebar = document.getElementById("sidebar");
const sidebarOverlay = document.getElementById("sidebarOverlay");
const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
const sidebarNewChatBtn = document.getElementById("sidebarNewChatBtn");
const sidebarLogoutBtn = document.getElementById("sidebarLogoutBtn");
const sidebarFeedbackBtn = document.getElementById("sidebarFeedbackBtn");
const sidebarList = document.getElementById("sidebarList");

// Feedback DOM elements
const feedbackScreen = document.getElementById("feedbackScreen");
const feedbackCategory = document.getElementById("feedbackCategory");
const feedbackMessage = document.getElementById("feedbackMessage");
const feedbackSubmitBtn = document.getElementById("feedbackSubmitBtn");
const feedbackBackBtn = document.getElementById("feedbackBackBtn");
const feedbackStatus = document.getElementById("feedbackStatus");

let isLoading = false;
let chatHistory = [];
let currentConversationId = null;

// --- Auth helpers ---

function getToken() {
  return sessionStorage.getItem("srt_token");
}

function setToken(token) {
  sessionStorage.setItem("srt_token", token);
}

function clearToken() {
  sessionStorage.removeItem("srt_token");
}

function authHeaders() {
  const token = getToken();
  const headers = { "Content-Type": "application/json" };
  if (token) headers["Authorization"] = "Bearer " + token;
  return headers;
}

function showLogin() {
  loginContainer.style.display = "flex";
  chatContainer.style.display = "none";
  closeSidebar();
  loginError.textContent = "";
  loginUsername.focus();
}

function showChat() {
  loginContainer.style.display = "none";
  chatContainer.style.display = "flex";
  loadConversations();
  userInput.focus();
}

function handleUnauthorized() {
  clearToken();
  showLogin();
}

// --- Sidebar ---

function openSidebar() {
  sidebar.classList.add("open");
  sidebarOverlay.classList.add("open");
}

function closeSidebar() {
  sidebar.classList.remove("open");
  sidebarOverlay.classList.remove("open");
}

sidebarToggleBtn.addEventListener("click", openSidebar);
sidebarCloseBtn.addEventListener("click", closeSidebar);
sidebarOverlay.addEventListener("click", closeSidebar);

// --- Conversation list ---

function formatDate(isoStr) {
  const d = new Date(isoStr);
  const now = new Date();
  const diffMs = now - d;
  const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));
  if (diffDays === 0) return "วันนี้";
  if (diffDays === 1) return "เมื่อวาน";
  if (diffDays < 7) return `${diffDays} วันก่อน`;
  return d.toLocaleDateString("th-TH", { day: "numeric", month: "short" });
}

async function loadConversations() {
  try {
    const res = await fetch(API_BASE + "/api/conversations", {
      headers: authHeaders(),
    });
    if (res.status === 401 || res.status === 403) {
      handleUnauthorized();
      return;
    }
    if (!res.ok) {
      console.warn("loadConversations failed:", res.status);
      return;
    }
    const conversations = await res.json();
    renderConversationList(conversations);
  } catch (err) {
    console.warn("loadConversations error:", err);
  }
}

function renderConversationList(conversations) {
  sidebarList.innerHTML = "";
  if (conversations.length === 0) {
    sidebarList.innerHTML = '<div class="sidebar-empty">ยังไม่มีประวัติสนทนา</div>';
    return;
  }
  conversations.forEach((conv) => {
    const item = document.createElement("div");
    item.className = "sidebar-item" + (conv.id === currentConversationId ? " active" : "");
    item.dataset.id = conv.id;

    const title = document.createElement("span");
    title.className = "sidebar-item-title";
    title.textContent = conv.title || "สนทนาใหม่";

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "sidebar-item-delete";
    deleteBtn.title = "ลบ";
    deleteBtn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M19 6v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6m3 0V4a2 2 0 012-2h4a2 2 0 012 2v2"/></svg>';

    deleteBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteConversation(conv.id);
    });

    item.addEventListener("click", () => {
      loadConversation(conv.id);
      closeSidebar();
    });

    item.appendChild(title);
    item.appendChild(deleteBtn);
    sidebarList.appendChild(item);
  });
}

async function loadConversation(convId) {
  try {
    const res = await fetch(API_BASE + "/api/conversations/" + convId, {
      headers: authHeaders(),
    });
    if (res.status === 401 || res.status === 403) {
      handleUnauthorized();
      return;
    }
    if (!res.ok) return;
    const conv = await res.json();

    // Reset chat area
    const rows = chatMessages.querySelectorAll(".message-row");
    rows.forEach((r) => r.remove());

    chatHistory = [];
    currentConversationId = convId;

    if (!conv.messages || conv.messages.length === 0) {
      welcomeScreen.style.display = "flex";
    } else {
      welcomeScreen.style.display = "none";
      conv.messages.forEach((msg) => {
        addMessage(msg.content, msg.role, msg.sources, msg.id, msg.feedback);
        chatHistory.push({ role: msg.role, content: msg.content });
      });
      // Keep only last 6 for context
      if (chatHistory.length > 6) chatHistory = chatHistory.slice(-6);
    }

    // Update active state in sidebar
    document.querySelectorAll(".sidebar-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.id === convId);
    });
  } catch {
    // silent fail
  }
}

async function deleteConversation(convId) {
  try {
    const res = await fetch(API_BASE + "/api/conversations/" + convId, {
      method: "DELETE",
      headers: authHeaders(),
    });
    if (res.status === 401 || res.status === 403) {
      handleUnauthorized();
      return;
    }
    if (!res.ok) return;

    // If we deleted the current conversation, start fresh
    if (convId === currentConversationId) {
      currentConversationId = null;
      chatHistory = [];
      resetChat();
    }

    // Remove from sidebar list
    const item = sidebarList.querySelector(`[data-id="${convId}"]`);
    if (item) item.remove();

    // Show empty state if no more conversations
    if (sidebarList.children.length === 0) {
      sidebarList.innerHTML = '<div class="sidebar-empty">ยังไม่มีประวัติสนทนา</div>';
    }
  } catch {
    // silent fail
  }
}

// --- Feedback ---

function showFeedback() {
  chatMessages.style.display = "none";
  document.querySelector(".chat-input-wrapper").style.display = "none";
  feedbackScreen.style.display = "flex";
  feedbackStatus.textContent = "";
  feedbackStatus.className = "feedback-status";
  feedbackMessage.value = "";
  feedbackCategory.value = "suggestion";
  closeSidebar();
}

function hideFeedback() {
  feedbackScreen.style.display = "none";
  chatMessages.style.display = "";
  document.querySelector(".chat-input-wrapper").style.display = "";
  userInput.focus();
}

async function submitFeedback() {
  const message = feedbackMessage.value.trim();
  if (!message) {
    feedbackStatus.textContent = "กรุณากรอกข้อความ";
    feedbackStatus.className = "feedback-status error";
    return;
  }

  feedbackSubmitBtn.disabled = true;
  feedbackStatus.textContent = "";
  feedbackStatus.className = "feedback-status";

  try {
    const res = await fetch(API_BASE + "/api/feedback", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        category: feedbackCategory.value,
        message: message,
      }),
    });

    if (res.status === 401 || res.status === 403) {
      handleUnauthorized();
      return;
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "ส่ง feedback ไม่สำเร็จ");
    }

    feedbackStatus.textContent = "ส่ง feedback สำเร็จ ขอบคุณครับ!";
    feedbackStatus.className = "feedback-status success";
    feedbackMessage.value = "";

    setTimeout(() => {
      hideFeedback();
    }, 1500);
  } catch (err) {
    feedbackStatus.textContent = err.message;
    feedbackStatus.className = "feedback-status error";
  } finally {
    feedbackSubmitBtn.disabled = false;
  }
}

sidebarFeedbackBtn.addEventListener("click", showFeedback);
feedbackBackBtn.addEventListener("click", hideFeedback);
feedbackSubmitBtn.addEventListener("click", submitFeedback);

// --- Init ---

async function init() {
  const token = getToken();
  if (!token) {
    showLogin();
    return;
  }
  try {
    const res = await fetch(API_BASE + "/api/health");
    if (res.ok) {
      showChat();
    } else {
      handleUnauthorized();
    }
  } catch {
    showChat();
  }
}

// --- Login ---

loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  loginError.textContent = "";
  loginBtn.disabled = true;
  loginBtn.textContent = "กำลังเข้าสู่ระบบ...";

  try {
    const res = await fetch(LOGIN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: loginUsername.value.trim(),
        password: loginPassword.value,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "เข้าสู่ระบบไม่สำเร็จ");
    }

    const data = await res.json();
    setToken(data.token);
    loginPassword.value = "";
    showChat();
  } catch (err) {
    loginError.textContent = err.message;
  } finally {
    loginBtn.disabled = false;
    loginBtn.textContent = "เข้าสู่ระบบ";
  }
});

// --- Logout ---

function doLogout() {
  clearToken();
  chatHistory = [];
  currentConversationId = null;
  resetChat();
  closeSidebar();
  showLogin();
}

logoutBtn.addEventListener("click", doLogout);
sidebarLogoutBtn.addEventListener("click", doLogout);

// --- New chat ---

function startNewChat() {
  chatHistory = [];
  currentConversationId = null;
  resetChat();
  closeSidebar();

  // Update active state
  document.querySelectorAll(".sidebar-item").forEach((el) => {
    el.classList.remove("active");
  });

  userInput.focus();
}

newChatBtn.addEventListener("click", startNewChat);
sidebarNewChatBtn.addEventListener("click", startNewChat);

function resetChat() {
  // Remove all message rows, keep welcome screen
  const rows = chatMessages.querySelectorAll(".message-row");
  rows.forEach((r) => r.remove());
  welcomeScreen.style.display = "flex";
}

// --- Textarea auto-resize ---

userInput.addEventListener("input", () => {
  userInput.style.height = "auto";
  userInput.style.height = Math.min(userInput.scrollHeight, 150) + "px";
  sendBtn.disabled = !userInput.value.trim();
});

// --- SVG helpers ---

function botAvatarSVG() {
  return `<svg width="18" height="18" viewBox="0 0 48 48" fill="none">
    <path d="M14 16h20v2H14zm0 6h16v2H14zm0 6h20v2H14zm0 6h12v2H14z" fill="white"/>
  </svg>`;
}

function userAvatarSVG() {
  return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2"/>
    <circle cx="12" cy="7" r="4"/>
  </svg>`;
}

// --- Chat functions ---

function createMessageRow(type) {
  const row = document.createElement("div");
  row.className = `message-row ${type}-row`;

  const avatar = document.createElement("div");
  avatar.className = `msg-avatar ${type}-avatar`;
  avatar.innerHTML = type === "bot" ? botAvatarSVG() : userAvatarSVG();

  const body = document.createElement("div");
  body.className = "msg-body";

  const content = document.createElement("div");
  content.className = "msg-content";
  body.appendChild(content);

  row.appendChild(avatar);
  row.appendChild(body);

  return { row, body, content };
}

function addMessage(text, type, sources = null, messageId = null, feedback = null) {
  welcomeScreen.style.display = "none";

  const { row, body, content } = createMessageRow(type);
  content.textContent = text;

  if (sources && sources.length > 0) {
    appendSources(body, sources);
  }

  if (type === "bot" && messageId) {
    body.appendChild(createFeedbackButtons(messageId, feedback));
  }

  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return { row, body, content };
}

function createFeedbackButtons(messageId, currentFeedback = null) {
  const container = document.createElement("div");
  container.className = "feedback-buttons";

  const upBtn = document.createElement("button");
  upBtn.className = "feedback-btn" + (currentFeedback === "up" ? " selected" : "");
  upBtn.innerHTML = "👍";
  upBtn.title = "ถูกใจ";

  const downBtn = document.createElement("button");
  downBtn.className = "feedback-btn" + (currentFeedback === "down" ? " selected" : "");
  downBtn.innerHTML = "👎";
  downBtn.title = "ไม่ถูกใจ";

  async function sendFeedback(fb) {
    try {
      const res = await fetch(API_BASE + "/api/messages/" + messageId + "/feedback", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ feedback: fb }),
      });
      if (res.status === 401 || res.status === 403) {
        handleUnauthorized();
        return;
      }
      if (res.ok) {
        upBtn.classList.toggle("selected", fb === "up");
        downBtn.classList.toggle("selected", fb === "down");
      }
    } catch (err) {
      console.warn("feedback error:", err);
    }
  }

  upBtn.addEventListener("click", () => {
    const isSelected = upBtn.classList.contains("selected");
    sendFeedback(isSelected ? "" : "up");
  });

  downBtn.addEventListener("click", () => {
    const isSelected = downBtn.classList.contains("selected");
    sendFeedback(isSelected ? "" : "down");
  });

  container.appendChild(upBtn);
  container.appendChild(downBtn);
  return container;
}

function appendSources(parentEl, sources) {
  const srcDiv = document.createElement("div");
  srcDiv.className = "sources";

  const toggle = document.createElement("div");
  toggle.className = "sources-toggle";

  const iconSvg = `<svg class="sources-toggle-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18l6-6-6-6"/></svg>`;
  toggle.innerHTML = iconSvg + " แหล่งอ้างอิง";

  toggle.addEventListener("click", () => {
    const list = srcDiv.querySelector(".sources-list");
    const icon = toggle.querySelector(".sources-toggle-icon");
    list.classList.toggle("open");
    icon.classList.toggle("open");
  });
  srcDiv.appendChild(toggle);

  const list = document.createElement("div");
  list.className = "sources-list";
  sources.forEach((s) => {
    const item = document.createElement("div");
    item.className = "source-item";
    const pages = s.pages ? s.pages.join(", ") : s.page;
    item.textContent = `${s.source} (หน้า ${pages})`;
    list.appendChild(item);
  });
  srcDiv.appendChild(list);
  parentEl.appendChild(srcDiv);
}

function addError(message) {
  welcomeScreen.style.display = "none";

  const { row, body } = createMessageRow("bot");
  const errDiv = document.createElement("div");
  errDiv.className = "error-content";
  errDiv.textContent = message;
  body.innerHTML = "";
  body.appendChild(errDiv);

  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showLoading() {
  welcomeScreen.style.display = "none";

  const { row, body } = createMessageRow("bot");
  row.id = "loading-row";
  const dots = document.createElement("div");
  dots.className = "loading-indicator";
  dots.innerHTML = "<span></span><span></span><span></span>";
  body.innerHTML = "";
  body.appendChild(dots);

  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeLoading() {
  const el = document.getElementById("loading-row");
  if (el) el.remove();
}

// --- Send message ---

async function sendMessage() {
  const message = userInput.value.trim();
  if (!message || isLoading) return;

  addMessage(message, "user");
  userInput.value = "";
  userInput.style.height = "auto";
  sendBtn.disabled = true;

  isLoading = true;
  showLoading();

  const { row: botRow, body: botBody, content: botContent } = createMessageRow("bot");
  let firstToken = true;

  try {
    const payload = {
      message,
      history: chatHistory.slice(-6),
    };
    if (currentConversationId) {
      payload.conversation_id = currentConversationId;
    }

    const res = await fetch(API_URL, {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(payload),
    });

    if (res.status === 401 || res.status === 403) {
      removeLoading();
      handleUnauthorized();
      return;
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    function processLines(lines) {
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;

        const jsonStr = line.slice(6);
        let event;
        try {
          event = JSON.parse(jsonStr);
        } catch {
          continue;
        }

        if (event.type === "token") {
          if (firstToken) {
            removeLoading();
            chatMessages.appendChild(botRow);
            firstToken = false;
          }
          botContent.textContent += event.content;
          chatMessages.scrollTop = chatMessages.scrollHeight;
        } else if (event.type === "done") {
          if (firstToken) {
            removeLoading();
            chatMessages.appendChild(botRow);
            firstToken = false;
          }
          botContent.textContent = botContent.textContent
            .replace(/\s*เอกสารที่ใช้ตอบ:?\s*$/, "")
            .trimEnd();
          if (event.sources && event.sources.length > 0) {
            appendSources(botBody, event.sources);
          }
          if (event.message_id) {
            botBody.appendChild(createFeedbackButtons(event.message_id));
          }
          chatHistory.push({ role: "user", content: message });
          chatHistory.push({ role: "bot", content: botContent.textContent });
          if (chatHistory.length > 6) chatHistory = chatHistory.slice(-6);

          // Track conversation id from server
          if (event.conversation_id) {
            currentConversationId = event.conversation_id;
            // Refresh sidebar to show new/updated conversation
            loadConversations();
          }

          chatMessages.scrollTop = chatMessages.scrollHeight;
        }
      }
    }

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop();
      processLines(lines);
    }

    // Process any remaining data in buffer after stream ends
    if (buffer.trim()) {
      processLines([buffer]);
    }

    if (firstToken) {
      removeLoading();
      botContent.textContent = "(ไม่ได้รับคำตอบ)";
      chatMessages.appendChild(botRow);
    }
  } catch (err) {
    removeLoading();
    if (firstToken) {
      addError(`เกิดข้อผิดพลาด: ${err.message}`);
    } else {
      botContent.textContent += `\n\n[เกิดข้อผิดพลาด: ${err.message}]`;
    }
  } finally {
    isLoading = false;
    sendBtn.disabled = !userInput.value.trim();
    userInput.focus();
  }
}

// --- Event listeners ---

sendBtn.addEventListener("click", sendMessage);

userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Suggestion buttons
document.querySelectorAll(".suggestion-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    userInput.value = btn.dataset.query;
    sendBtn.disabled = false;
    sendMessage();
  });
});

// Start
init();

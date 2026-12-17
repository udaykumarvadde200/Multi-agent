let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;
let waitingForSelection = false;
let supabaseClient = null;
let authEnabled = false;
let accessToken = null;

const AGENT_LABELS = {
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;

  if (isLoading && mode === "draft") {
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    element.innerHTML = DOMPurify.sanitize(marked.parse(markdown || ""));
  } else {
    element.textContent = markdown || "";
  }
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");

  reasoning.textContent = data.supervisor_reasoning || "Supervisor routing completed.";
  chips.innerHTML = "";

  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("span");
    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;
    chips.appendChild(chip);
  });

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false) {
  latestAnswerMarkdown = answer || "";

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultTitle = document.getElementById("resultTitle");

  renderMarkdown(resultBox, latestAnswerMarkdown);
  threadInfo.textContent = `Thread ID: ${threadId}`;
  resultTitle.textContent = isDraft ? "Draft Travel Plan" : "Your Final AI Travel Plan";
  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function showSelection(data) {
  waitingForSelection = true;
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");

  const section = document.getElementById("selectionSection");
  const question = document.getElementById("selectionQuestion");
  const container = document.getElementById("selectionOptions");

  question.textContent = data.interrupt_question || "Choose your preferred option:";
  container.innerHTML = "";

  (data.interrupt_options || []).forEach((opt, idx) => {
    const label = document.createElement("label");
    label.className = "selection-card";

    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "hitl_choice";
    radio.value = opt.id;
    if (idx === 0) radio.checked = true;

    const text = document.createElement("span");
    text.textContent = opt.label || opt.id;

    label.appendChild(radio);
    label.appendChild(text);
    container.appendChild(label);
  });

  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideSelection() {
  waitingForSelection = false;
  document.getElementById("selectionSection").classList.add("hidden");
  document.getElementById("selectionOptions").innerHTML = "";
}

function handleWorkflowResponse(data) {
  showWorkflow(data);

  if (data.requires_selection) {
    hideApproval();
    showSelection(data);
  } else if (data.requires_approval) {
    hideSelection();
    showResult(data.itinerary || data.answer, data.thread_id, true);
    showApproval(data);
  } else {
    hideSelection();
    hideApproval();
    showResult(data.answer, data.thread_id, false);
  }
}

function showApproval(data) {
  waitingForApproval = true;
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  approvalRequest.textContent = data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";
  section.classList.remove("hidden");
}

function hideApproval() {
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function initAuth() {
  try {
    const res = await fetch("/api/auth/config");
    const cfg = await res.json();
    authEnabled = Boolean(cfg.enabled);
    if (!authEnabled || typeof window.supabase === "undefined") {
      return;
    }

    document.getElementById("authSection").classList.remove("hidden");
    const urlParams = new URLSearchParams(window.location.search);
    const hashParams = new URLSearchParams(window.location.hash.replace(/^#/, ""));
    const authError = urlParams.get("error_description") || hashParams.get("error_description");
    if (authError) {
      showError(authError);
    }

    supabaseClient = window.supabase.createClient(cfg.supabase_url, cfg.supabase_anon_key);

    const { data } = await supabaseClient.auth.getSession();
    updateAuthUI(data.session);

    supabaseClient.auth.onAuthStateChange((_event, session) => {
      updateAuthUI(session);
      if (session && (window.location.hash.includes("access_token") || window.location.search.includes("code="))) {
        window.history.replaceState({}, document.title, window.location.pathname);
      }
    });
  } catch (_err) {
    // Auth config lookup failed; keep auth hidden.
  }
}

function updateAuthUI(session) {
  const loggedOut = document.getElementById("authLoggedOut");
  const loggedIn = document.getElementById("authLoggedIn");
  const userLabel = document.getElementById("authUserLabel");

  if (session && session.access_token) {
    accessToken = session.access_token;
    userLabel.textContent = `Signed in as ${session.user?.email || "user"}`;
    loggedOut.classList.add("hidden");
    loggedIn.classList.remove("hidden");
  } else {
    accessToken = null;
    currentThreadId = null;
    localStorage.removeItem("travel_thread_id");
    loggedOut.classList.remove("hidden");
    loggedIn.classList.add("hidden");
  }
}

async function signInWithSupabase() {
  hideError();
  if (!supabaseClient) return;
  const email = document.getElementById("authEmail").value.trim();
  const password = document.getElementById("authPassword").value;
  if (!email || !password) {
    showError("Enter email and password to sign in.");
    return;
  }
  const { error } = await supabaseClient.auth.signInWithPassword({ email, password });
  if (error) showError(error.message);
}

async function signUpWithSupabase() {
  hideError();
  if (!supabaseClient) return;
  const email = document.getElementById("authEmail").value.trim();
  const password = document.getElementById("authPassword").value;
  if (!email || !password) {
    showError("Enter email and password to sign up.");
    return;
  }
  const { data, error } = await supabaseClient.auth.signUp({ email, password });
  if (error) {
    showError(error.message);
  } else if (!data.session) {
    showError("Account created! Check your email to confirm before signing in.");
  }
}

async function signOutSupabase() {
  hideError();
  if (!supabaseClient) return;
  await supabaseClient.auth.signOut();
}

function authHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`;
  }
  return headers;
}

async function sendMessage() {
  hideError();

  if (authEnabled && !accessToken) {
    showError("Please sign in first to generate a travel plan.");
    return;
  }

  if (waitingForApproval || waitingForSelection) {
    showError("Please complete the current selection or approval step before starting another plan.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  setLoading(true, "draft");

  try {
    const response = await fetch("/api/travel", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        message: message,
        thread_id: currentThreadId
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Something went wrong.");
    }

    currentThreadId = data.thread_id;
    localStorage.setItem("travel_thread_id", currentThreadId);

    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "draft");
  }
}

async function submitSelection() {
  hideError();

  if (!currentThreadId || !waitingForSelection) {
    showError("No selection step is currently active.");
    return;
  }

  const chosen = document.querySelector('input[name="hitl_choice"]:checked');
  if (!chosen) {
    showError("Please select one option first.");
    return;
  }

  setLoading(true, "approval");
  try {
    const response = await fetch("/api/travel/select", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        thread_id: currentThreadId,
        choice_id: chosen.value
      })
    });
    const data = await response.json();
    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Could not submit your selection.");
    }
    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError("Please enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/approve", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        feedback: feedback
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Could not resume the travel workflow.");
    }

    showWorkflow(data);
    hideApproval();
    showResult(data.answer, data.thread_id, false);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const resultBox = document.getElementById("resultBox");
  const text = resultBox.innerText;

  if (!text) {
    return;
  }

  navigator.clipboard.writeText(text)
    .then(() => {
      const copyBtn = document.querySelector(".copy-btn");
      const oldText = copyBtn.textContent;
      copyBtn.textContent = "Copied!";

      setTimeout(() => {
        copyBtn.textContent = oldText;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");
  const oldText = downloadBtn.textContent;
  downloadBtn.textContent = "Preparing PDF...";
  downloadBtn.disabled = true;

  const options = {
    margin: 0.5,
    filename: "ai-travel-plan.pdf",
    image: {
      type: "jpeg",
      quality: 0.98
    },
    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff"
    },
    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },
    pagebreak: {
      mode: ["avoid-all", "css", "legacy"]
    }
  };

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()
    .then(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
    })
    .catch(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
      showError("Could not download PDF.");
    });
}

document.addEventListener("DOMContentLoaded", initAuth);

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    sendMessage();
  }
});

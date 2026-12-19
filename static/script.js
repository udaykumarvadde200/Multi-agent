let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;
let waitingForSelection = false;
let waitingForClarification = false;
let activePopupKind = null;
let currentSelectionStep = null;
let currentSelectionOptions = [];
let currentSelectionMulti = false;
let activeSelectionFilter = "all";
let selectedChoiceId = null;
let selectedChoiceIds = new Set();
let supabaseClient = null;
let authEnabled = false;
let accessToken = null;

const AGENT_LABELS = {
  supervisor: "🧭 Supervisor",
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  destination_agent: "📍 Destination Agent",
  weather_agent: "🌦️ Weather Agent",
  route_agent: "🗺️ Route Agent",
  transport_agent: "🚗 Transport Agent",
  price_research_agent: "🔎 Price Research",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent",
  critic_agent: "🛡️ Critic Agent"
};

let tripMapInstance = null;

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");
  const selectConfirmBtn = document.getElementById("selectConfirmBtn");
  const clarifyConfirmBtn = document.getElementById("clarifyConfirmBtn");
  const changeFlightBtn = document.getElementById("changeFlightBtn");
  const changeAttractionsBtn = document.getElementById("changeAttractionsBtn");
  const changeHotelBtn = document.getElementById("changeHotelBtn");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;
  if (selectConfirmBtn) {
    selectConfirmBtn.disabled = isLoading;
  }
  if (clarifyConfirmBtn) {
    clarifyConfirmBtn.disabled = isLoading;
  }
  if (changeFlightBtn) {
    changeFlightBtn.disabled = isLoading;
  }
  if (changeAttractionsBtn) {
    changeAttractionsBtn.disabled = isLoading;
  }
  if (changeHotelBtn) {
    changeHotelBtn.disabled = isLoading;
  }

  if (isLoading && mode === "draft") {
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
  if (reviseBtn) {
    reviseBtn.textContent = (isLoading && mode === "revise") ? "Revising draft..." : "Revise Using Feedback";
  }
  if (approveBtn) {
    approveBtn.textContent = (isLoading && mode === "approve") ? "Finalizing plan..." : "Approve & Generate Final";
  }
}

function showError(message) {
  if (activePopupKind === "clarify") {
    const errEl = document.getElementById("clarifyErrors");
    if (errEl) {
      errEl.textContent = message;
      errEl.classList.remove("hidden");
    }
  } else if (activePopupKind === "selection") {
    const summaryEl = document.getElementById("selectionPickedSummary");
    if (summaryEl) {
      summaryEl.textContent = message;
      summaryEl.classList.add("error-highlight");
    }
  }
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  if (!activePopupKind) {
    errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
  const summaryEl = document.getElementById("selectionPickedSummary");
  if (summaryEl) {
    summaryEl.classList.remove("error-highlight");
  }
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && activePopupKind) {
    minimizeActivePopup(activePopupKind);
  }
});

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

  const statusGrid = document.getElementById("agentStatusesGrid");
  if (statusGrid) {
    statusGrid.innerHTML = "";
    const statuses = data.agent_statuses || {};
    Object.keys(AGENT_LABELS).forEach((agentKey) => {
      const st = statuses[agentKey];
      if (!st) return;
      const pill = document.createElement("div");
      pill.className = `agent-status-pill ${st}`;
      const labelSpan = document.createElement("span");
      labelSpan.textContent = AGENT_LABELS[agentKey];
      const badgeSpan = document.createElement("span");
      badgeSpan.className = "st-badge";
      badgeSpan.textContent = st;
      pill.appendChild(labelSpan);
      pill.appendChild(badgeSpan);
      statusGrid.appendChild(pill);
    });
  }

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

function hidePopupBanner() {
  const banner = document.getElementById("popupResumeBanner");
  if (banner) {
    banner.classList.add("hidden");
  }
}

function minimizeActivePopup(kind) {
  activePopupKind = kind;
  if (kind === "clarify") {
    document.getElementById("clarifySection").classList.add("hidden");
  } else if (kind === "selection") {
    document.getElementById("selectionSection").classList.add("hidden");
  }
  const banner = document.getElementById("popupResumeBanner");
  const text = document.getElementById("popupResumeText");
  if (banner && text) {
    if (kind === "clarify") {
      text.textContent = "📝 Missing trip details needed to continue planning.";
    } else if (currentSelectionStep === "select_flight") {
      text.textContent = "✈️ Select your preferred flight & cabin class to continue.";
    } else if (currentSelectionStep === "select_attractions") {
      text.textContent = "📍 Select the attractions you want to visit to find nearby hotels.";
    } else {
      text.textContent = "🏨 Select your preferred hotel & room sharing to continue.";
    }
    banner.classList.remove("hidden");
  }
}

function reopenActivePopup() {
  hidePopupBanner();
  if (activePopupKind === "clarify" && waitingForClarification) {
    document.getElementById("clarifySection").classList.remove("hidden");
  } else if (activePopupKind === "selection" && waitingForSelection) {
    document.getElementById("selectionSection").classList.remove("hidden");
  }
}

function formatAmount(amount, currency) {
  const num = Number(String(amount).replace(/,/g, "").trim());
  const curr = (currency || "INR").toUpperCase();
  if (!Number.isFinite(num)) {
    return `${amount} ${curr}`.trim();
  }
  const formatted = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(Math.round(num));
  return curr === "INR" ? `₹${formatted}` : `${formatted} ${curr}`;
}

function formatDurationMinutes(totalMinutes) {
  const n = Number(totalMinutes);
  if (!Number.isFinite(n) || n <= 0) return "";
  const hrs = Math.floor(n / 60);
  const mins = Math.round(n % 60);
  return hrs > 0 ? `${hrs}h ${mins}m` : `${mins}m`;
}

function getSharingVisuals(code) {
  if (code === "3_share") {
    return { badge: "🛏️🛏️🛏️ 3-Sharing", tagClass: "sharing-3" };
  }
  if (code === "2_share") {
    return { badge: "🛏️🛏️ 2-Sharing", tagClass: "sharing-2" };
  }
  if (code === "full_property") {
    return { badge: "🏡 Full Property", tagClass: "sharing-3" };
  }
  return { badge: "🛏️ 1-Sharing (Single)", tagClass: "sharing-1" };
}

function renderStepper(containerId, activeStep) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const steps = [
    { id: "clarify", label: "1. 📝 Details" },
    { id: "select_flight", label: "2. ✈️ Flight" },
    { id: "select_attractions", label: "3. 📍 Attractions" },
    { id: "select_hotel", label: "4. 🏨 Hotel" },
    { id: "review", label: "5. ✅ Review" }
  ];
  const order = ["clarify", "select_flight", "select_attractions", "select_hotel", "review"];
  const activeIdx = order.indexOf(activeStep);
  el.innerHTML = "";
  steps.forEach((step, idx) => {
    const pill = document.createElement("span");
    pill.className = "step-pill";
    let text = step.label;
    if (idx < activeIdx) {
      pill.classList.add("done");
      text += " ✓";
    } else if (idx === activeIdx) {
      pill.classList.add("active");
    }
    pill.textContent = text;
    el.appendChild(pill);
  });
}

function showClarification(data) {
  waitingForClarification = true;
  waitingForSelection = false;
  waitingForApproval = false;
  activePopupKind = "clarify";
  hidePopupBanner();
  document.getElementById("selectionSection").classList.add("hidden");
  document.getElementById("approvalSection").classList.add("hidden");

  const section = document.getElementById("clarifySection");
  const question = document.getElementById("clarifyQuestion");
  const errEl = document.getElementById("clarifyErrors");
  const container = document.getElementById("clarifyFields");

  question.textContent = data.interrupt_question || "Please confirm missing trip details to continue:";
  const valErrors = data.interrupt_validation_errors || [];
  if (valErrors.length) {
    errEl.textContent = valErrors.join(" ");
    errEl.classList.remove("hidden");
  } else {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }

  container.innerHTML = "";
  (data.interrupt_fields || []).forEach((field) => {
    const wrap = document.createElement("div");
    wrap.className = "clarify-field";

    const label = document.createElement("label");
    label.htmlFor = `clarify_${field.key}`;
    label.textContent = field.label + (field.required ? " *" : "");

    const input = document.createElement("input");
    input.id = `clarify_${field.key}`;
    input.name = field.key;
    input.type = field.type || "text";
    input.placeholder = field.placeholder || "";
    if (field.value) {
      input.value = String(field.value);
    }
    if (field.required) {
      input.required = true;
    }
    input.dataset.required = field.required ? "true" : "false";
    input.dataset.label = field.label || field.key;

    wrap.appendChild(label);
    wrap.appendChild(input);
    container.appendChild(wrap);
  });

  section.classList.remove("hidden");
}

function hideClarification() {
  waitingForClarification = false;
  if (activePopupKind === "clarify") {
    activePopupKind = null;
    hidePopupBanner();
  }
  document.getElementById("clarifySection").classList.add("hidden");
  document.getElementById("clarifyFields").innerHTML = "";
  const errEl = document.getElementById("clarifyErrors");
  if (errEl) {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }
}

function matchesSelectionFilter(opt) {
  if (activeSelectionFilter === "all") return true;
  if (currentSelectionStep === "select_flight") {
    const cabin = (opt.cabin || "economy").toLowerCase();
    if (activeSelectionFilter === "nonstop") {
      return Number(opt.stops) === 0;
    }
    return cabin === activeSelectionFilter;
  }
  if (currentSelectionStep === "select_attractions") {
    return (opt.city || "").toLowerCase() === activeSelectionFilter;
  }
  return (opt.sharing || "") === activeSelectionFilter;
}

function updatePickedSummary(opt) {
  const summaryEl = document.getElementById("selectionPickedSummary");
  if (!summaryEl) return;
  if (currentSelectionStep === "select_attractions") {
    if (!selectedChoiceIds.size) {
      summaryEl.textContent = "Check one or more 📍 attractions above so I can find the best-located hotels.";
      return;
    }
    const names = currentSelectionOptions
      .filter((o) => selectedChoiceIds.has(o.id))
      .map((o) => o.name);
    summaryEl.textContent = `📍 Selected (${names.length}): ${names.join(", ")}`;
    return;
  }
  if (!opt) {
    summaryEl.textContent =
      currentSelectionStep === "select_flight"
        ? "Click a ✈️ flight card above to select it and continue."
        : "Click a 🏨 hotel & room-sharing card above to select it and continue.";
    return;
  }
  if (currentSelectionStep === "select_flight") {
    const airlineText = (opt.airlines || []).join(", ") || opt.label || opt.id;
    const priceText = formatAmount(opt.price, opt.currency);
    summaryEl.textContent = `✈️ Selected: [${opt.cabin || "Economy"}] ${airlineText} · ${priceText} /person`;
  } else {
    const vis = getSharingVisuals(opt.sharing);
    const priceObj = opt.price || {};
    const nightlyVal = opt.nightly_total ?? priceObj.per_night_total;
    const stayVal = opt.stay_total ?? priceObj.amount;
    const nightlyText = nightlyVal != null ? `${formatAmount(nightlyVal, opt.currency)}/night` : "Price unavailable";
    const staySuffix = stayVal != null ? ` · Total stay: ${formatAmount(stayVal, opt.currency)}` : "";
    summaryEl.textContent = `🏨 Selected: ${opt.name || "Hotel"} (${vis.badge}) · ${nightlyText}${staySuffix}`;
  }
}

function toggleAttractionChoice(opt) {
  if (selectedChoiceIds.has(opt.id)) {
    selectedChoiceIds.delete(opt.id);
  } else {
    selectedChoiceIds.add(opt.id);
  }
  document.querySelectorAll("#selectionOptions .choice-card").forEach((card) => {
    const box = card.querySelector('input[type="checkbox"]');
    if (!box) return;
    const isChecked = selectedChoiceIds.has(box.value);
    box.checked = isChecked;
    card.classList.toggle("selected", isChecked);
  });
  updatePickedSummary(null);
}

function selectChoiceCard(opt) {
  if (currentSelectionMulti) {
    toggleAttractionChoice(opt);
    return;
  }
  selectedChoiceId = opt.id;
  document.querySelectorAll("#selectionOptions .choice-card").forEach((card) => {
    const radio = card.querySelector('input[type="radio"]');
    const isMatch = radio && radio.value === opt.id;
    if (radio) radio.checked = isMatch;
    card.classList.toggle("selected", Boolean(isMatch));
  });
  updatePickedSummary(opt);
}

function buildChoiceCard(opt, index) {
  const label = document.createElement("label");
  label.className = "choice-card";
  const isPicked = currentSelectionMulti ? selectedChoiceIds.has(opt.id) : opt.id === selectedChoiceId;
  if (isPicked) {
    label.classList.add("selected");
  }

  const selector = document.createElement("input");
  selector.type = currentSelectionMulti ? "checkbox" : "radio";
  selector.name = "hitl_choice";
  selector.value = opt.id;
  selector.checked = isPicked;
  selector.addEventListener("change", (ev) => {
    ev.stopPropagation();
    selectChoiceCard(opt);
  });

  const symbolBadge = document.createElement("span");
  symbolBadge.className = "choice-symbol-badge";
  const safeImg = typeof opt.image_url === "string" && /^https?:\/\//i.test(opt.image_url) ? opt.image_url : null;
  if (currentSelectionStep === "select_hotel" && safeImg) {
    const img = document.createElement("img");
    img.src = safeImg;
    img.alt = opt.name || "Hotel";
    img.className = "hotel-thumb";
    img.loading = "lazy";
    img.onerror = () => {
      symbolBadge.textContent = "🏨";
    };
    symbolBadge.appendChild(img);
  } else {
    symbolBadge.textContent =
      currentSelectionStep === "select_flight"
        ? "✈️"
        : currentSelectionStep === "select_attractions"
          ? "📍"
          : "🏨";
  }

  const mainCol = document.createElement("div");
  mainCol.className = "choice-main";

  const titleRow = document.createElement("div");
  titleRow.className = "choice-title-row";

  const titleEl = document.createElement("span");
  titleEl.className = "choice-title";

  const metaRow = document.createElement("div");
  metaRow.className = "choice-meta";

  const priceCol = document.createElement("div");
  priceCol.className = "choice-price-col";

  const priceMain = document.createElement("span");
  priceMain.className = "choice-price-main";

  const priceSub = document.createElement("span");
  priceSub.className = "choice-price-sub";

  if (currentSelectionStep === "select_flight") {
    const airlines = (opt.airlines || []).join(", ") || "Flight";
    const fNos = (opt.flight_numbers || []).join(", ");
    titleEl.textContent = fNos ? `${airlines} (${fNos})` : airlines;
    titleRow.appendChild(titleEl);

    const cabinTag = document.createElement("span");
    const cabinName = opt.cabin || "Economy";
    cabinTag.className = "choice-tag" + (cabinName.toLowerCase() === "business" ? " business" : "");
    cabinTag.textContent = cabinName.toLowerCase() === "business" ? `👑 ${cabinName}` : `✈️ ${cabinName}`;
    titleRow.appendChild(cabinTag);

    if (index === 0) {
      const cheapTag = document.createElement("span");
      cheapTag.className = "choice-tag cheapest";
      cheapTag.textContent = "Cheapest";
      titleRow.appendChild(cheapTag);
    }

    const parts = [];
    if (opt.departure_time || opt.arrival_time) {
      parts.push(`🛫 ${opt.departure_time || "-"} → 🛬 ${opt.arrival_time || "-"}`);
    }
    const stopsVal = Number(opt.stops);
    parts.push(stopsVal === 0 ? "⚡ Nonstop" : `🔄 ${Number.isFinite(stopsVal) ? stopsVal : 1} stop(s)`);
    const durStr = formatDurationMinutes(opt.total_duration_min);
    if (durStr) parts.push(`⏱️ ${durStr}`);
    metaRow.textContent = parts.join("  ·  ");

    priceMain.textContent = formatAmount(opt.price, opt.currency);
    priceSub.textContent = "per person";
    mainCol.appendChild(titleRow);
    mainCol.appendChild(metaRow);
  } else if (currentSelectionStep === "select_attractions") {
    titleEl.textContent = opt.name || "Attraction";
    titleRow.appendChild(titleEl);

    if (opt.city) {
      const cityTag = document.createElement("span");
      cityTag.className = "choice-tag";
      cityTag.textContent = opt.city;
      titleRow.appendChild(cityTag);
    }
    if (opt.category) {
      const catTag = document.createElement("span");
      catTag.className = "choice-tag sharing-3";
      catTag.textContent = opt.category;
      titleRow.appendChild(catTag);
    }
    mainCol.appendChild(titleRow);

    const addrText = opt.formatted_address || opt.address || opt.area;
    if (addrText) {
      const addrEl = document.createElement("div");
      addrEl.className = "choice-address";
      addrEl.textContent = `📌 ${addrText}`;
      mainCol.appendChild(addrEl);
    }

    const cats = (opt.categories || []).slice(0, 4);
    if (cats.length) {
      const catDiv = document.createElement("div");
      catDiv.className = "amenity-pills";
      cats.forEach((c) => {
        const pill = document.createElement("span");
        pill.className = "amenity-pill";
        pill.textContent = c;
        catDiv.appendChild(pill);
      });
      mainCol.appendChild(catDiv);
    }

    const infoBits = [];
    if (opt.coordinates && opt.coordinates.latitude != null && opt.coordinates.longitude != null) {
      infoBits.push(`🌐 ${Number(opt.coordinates.latitude).toFixed(4)}, ${Number(opt.coordinates.longitude).toFixed(4)}`);
    } else {
      infoBits.push("Coordinates pending");
    }
    const dsName = (opt.datasource && opt.datasource.sourcename) || opt.source || opt.provider || "geoapify_openstreetmap";
    infoBits.push(`Source: ${dsName}`);
    metaRow.textContent = infoBits.join("  ·  ");
    mainCol.appendChild(metaRow);

    const distM = opt.distance_from_destination_m ?? opt.distance_meters;
    if (distM != null && Number.isFinite(Number(distM))) {
      const mVal = Number(distM);
      priceMain.textContent = mVal >= 1000 ? `${(mVal / 1000).toFixed(2)} km` : `${Math.round(mVal)} m`;
      priceSub.textContent = "from centre (straight-line)";
    } else if (opt.distance_km != null) {
      priceMain.textContent = `${opt.distance_km} km`;
      priceSub.textContent = "from centre (straight-line)";
    } else {
      priceMain.textContent = "📍 Place";
      priceSub.textContent = opt.source || opt.provider || "geoapify";
    }
  } else {
    titleEl.textContent = opt.name || "Hotel";
    titleRow.appendChild(titleEl);

    const vis = getSharingVisuals(opt.sharing);
    const shareTag = document.createElement("span");
    shareTag.className = `choice-tag ${vis.tagClass}`;
    shareTag.textContent = vis.badge;
    titleRow.appendChild(shareTag);

    if (opt.rating != null) {
      const rateTag = document.createElement("span");
      rateTag.className = "choice-tag";
      rateTag.textContent = opt.review_count
        ? `⭐ ${opt.rating} (${opt.review_count})`
        : `⭐ ${opt.rating}`;
      titleRow.appendChild(rateTag);
    }
    if (index === 0) {
      const topTag = document.createElement("span");
      topTag.className = "choice-tag cheapest";
      topTag.textContent = opt.ranking_score != null ? "Top Recommended" : "Cheapest";
      titleRow.appendChild(topTag);
    }
    mainCol.appendChild(titleRow);

    if (opt.address) {
      const addrEl = document.createElement("div");
      addrEl.className = "choice-address";
      addrEl.textContent = `📌 ${opt.address}`;
      mainCol.appendChild(addrEl);
    }

    const rooms = Number(opt.rooms_needed || 1);
    const roomWord = rooms === 1 ? "room" : "rooms";
    const metaParts = [];
    if (opt.rate_per_night != null) {
      metaParts.push(`🚪 ${rooms} ${roomWord} × ${formatAmount(opt.rate_per_night, opt.currency)}/night`);
    } else {
      metaParts.push(`🚪 ${rooms} ${roomWord} · Rate unavailable`);
    }
    if (opt.nights) {
      metaParts.push(`🌙 ${opt.nights} night${opt.nights === 1 ? "" : "s"}`);
    }
    metaRow.textContent = metaParts.join("  ·  ");
    mainCol.appendChild(metaRow);

    const travelLegs = opt.travel_to_attractions || [];
    if (travelLegs.length) {
      const travelDiv = document.createElement("div");
      travelDiv.className = "choice-travel-list";
      travelLegs.slice(0, 4).forEach((leg) => {
        const chip = document.createElement("span");
        chip.className = "travel-chip";
        if (leg.duration_minutes != null) {
          const distStr = leg.distance_km != null ? ` (${leg.distance_km} km)` : "";
          chip.textContent = `🚗 ${leg.attraction}: ${leg.duration_minutes} min${distStr}`;
        } else if (leg.distance_km != null) {
          chip.textContent = `📏 ${leg.attraction}: ~${leg.distance_km} km est.`;
        } else {
          chip.textContent = `📍 ${leg.attraction}: route unavailable`;
        }
        travelDiv.appendChild(chip);
      });
      mainCol.appendChild(travelDiv);
    }

    const amens = opt.amenities || [];
    if (amens.length) {
      const amenDiv = document.createElement("div");
      amenDiv.className = "amenity-pills";
      amens.slice(0, 5).forEach((a) => {
        const pill = document.createElement("span");
        pill.className = "amenity-pill";
        pill.textContent = a;
        amenDiv.appendChild(pill);
      });
      mainCol.appendChild(amenDiv);
    }

    const reasons = opt.recommendation_reasons || [];
    if (reasons.length) {
      const ul = document.createElement("ul");
      ul.className = "reason-list";
      reasons.slice(0, 3).forEach((r) => {
        const li = document.createElement("li");
        li.textContent = r;
        ul.appendChild(li);
      });
      mainCol.appendChild(ul);
    }

    const metaFooter = document.createElement("div");
    metaFooter.className = "choice-meta-footer";
    const provSpan = document.createElement("span");
    provSpan.textContent = `Source: ${opt.provider || "serpapi_google_hotels"}${opt.retrieved_at ? " · " + opt.retrieved_at : ""}`;
    metaFooter.appendChild(provSpan);
    if (typeof opt.booking_url === "string" && /^https?:\/\//i.test(opt.booking_url)) {
      const link = document.createElement("a");
      link.href = opt.booking_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "booking-link";
      link.textContent = "View Booking Link ↗";
      link.addEventListener("click", (e) => e.stopPropagation());
      metaFooter.appendChild(link);
    }
    mainCol.appendChild(metaFooter);

    const priceObj = opt.price || {};
    const stayAmt = opt.stay_total ?? priceObj.amount;
    const nightlyAmt = opt.nightly_total ?? priceObj.per_night_total;
    if (stayAmt != null) {
      priceMain.textContent = formatAmount(stayAmt, opt.currency);
      priceSub.textContent = nightlyAmt != null
        ? `Total stay (${formatAmount(nightlyAmt, opt.currency)}/night)`
        : "Total stay";
    } else if (nightlyAmt != null) {
      priceMain.textContent = `${formatAmount(nightlyAmt, opt.currency)} /night`;
      priceSub.textContent = `${rooms} ${roomWord}/night`;
    } else {
      priceMain.textContent = "Price Unavailable";
      priceSub.textContent = "Not treated as 0";
    }
  }

  priceCol.appendChild(priceMain);
  priceCol.appendChild(priceSub);

  label.appendChild(selector);
  label.appendChild(symbolBadge);
  label.appendChild(mainCol);
  label.appendChild(priceCol);
  if (!currentSelectionMulti) {
    label.addEventListener("click", () => selectChoiceCard(opt));
  }
  return label;
}

function buildFilterPills() {
  const filtersEl = document.getElementById("selectionFilters");
  if (!filtersEl) return;
  filtersEl.innerHTML = "";

  const defs = [];
  if (currentSelectionStep === "select_flight") {
    const econCount = currentSelectionOptions.filter((o) => (o.cabin || "").toLowerCase() === "economy").length;
    const bizCount = currentSelectionOptions.filter((o) => (o.cabin || "").toLowerCase() === "business").length;
    const nonstopCount = currentSelectionOptions.filter((o) => Number(o.stops) === 0).length;
    defs.push({ id: "all", label: `All (${currentSelectionOptions.length})` });
    if (econCount > 0) defs.push({ id: "economy", label: `✈️ Economy (${econCount})` });
    if (bizCount > 0) defs.push({ id: "business", label: `👑 Business (${bizCount})` });
    if (nonstopCount > 0) defs.push({ id: "nonstop", label: `⚡ Nonstop (${nonstopCount})` });
  } else if (currentSelectionStep === "select_attractions") {
    defs.push({ id: "all", label: `All (${currentSelectionOptions.length})` });
    const cities = [...new Set(currentSelectionOptions.map((o) => o.city).filter(Boolean))];
    if (cities.length > 1) {
      cities.forEach((c) => {
        const cnt = currentSelectionOptions.filter((o) => o.city === c).length;
        defs.push({ id: c.toLowerCase(), label: `📍 ${c} (${cnt})` });
      });
    }
  } else {
    defs.push({ id: "all", label: `All (${currentSelectionOptions.length})` });
    [
      ["3_share", "🛏️ 3-Sharing"],
      ["2_share", "🛏️ 2-Sharing"],
      ["single_share", "🛏️ 1-Sharing"],
      ["full_property", "🏡 Full Property"]
    ].forEach(([code, lbl]) => {
      const cnt = currentSelectionOptions.filter((o) => o.sharing === code).length;
      if (cnt > 0) defs.push({ id: code, label: `${lbl} (${cnt})` });
    });
  }

  defs.forEach((def) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-pill" + (activeSelectionFilter === def.id ? " active" : "");
    btn.textContent = def.label;
    btn.addEventListener("click", () => {
      activeSelectionFilter = def.id;
      buildFilterPills();
      filterSelectionCards();
    });
    filtersEl.appendChild(btn);
  });

  if (currentSelectionStep === "select_attractions") {
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "filter-pill";
    allBtn.textContent = "✓ Select All";
    allBtn.addEventListener("click", () => {
      currentSelectionOptions.forEach((o) => selectedChoiceIds.add(o.id));
      filterSelectionCards();
      updatePickedSummary(null);
    });
    filtersEl.appendChild(allBtn);
  }
}

function filterSelectionCards() {
  const container = document.getElementById("selectionOptions");
  const searchInput = document.getElementById("selectionSearch");
  const term = (searchInput ? searchInput.value : "").trim().toLowerCase();
  container.innerHTML = "";

  const visible = currentSelectionOptions
    .map((opt, idx) => ({ opt, idx }))
    .filter(({ opt }) => {
      if (!matchesSelectionFilter(opt)) return false;
      if (!term) return true;
      const haystack = [
        opt.label,
        opt.name,
        opt.cabin,
        ...(opt.airlines || []),
        ...(opt.flight_numbers || [])
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(term);
    });

  if (!visible.length) {
    const empty = document.createElement("div");
    empty.className = "selection-empty-note";
    empty.textContent = "No options match the selected filter. Try 'All' or clear the search box.";
    container.appendChild(empty);
    return;
  }

  visible.forEach(({ opt, idx }) => {
    container.appendChild(buildChoiceCard(opt, idx));
  });
}

function showSelection(data) {
  waitingForSelection = true;
  waitingForClarification = false;
  waitingForApproval = false;
  activePopupKind = "selection";
  hidePopupBanner();
  document.getElementById("clarifySection").classList.add("hidden");
  document.getElementById("approvalSection").classList.add("hidden");

  const section = document.getElementById("selectionSection");
  const iconEl = document.getElementById("selectionStepIcon");
  const badge = document.getElementById("selectionStepBadge");
  const question = document.getElementById("selectionQuestion");
  const searchInput = document.getElementById("selectionSearch");

  currentSelectionStep = data.interrupt_step || "select_flight";
  currentSelectionOptions = data.interrupt_options || [];
  currentSelectionMulti = Boolean(data.interrupt_multi_select) || currentSelectionStep === "select_attractions";
  activeSelectionFilter = "all";
  selectedChoiceId = null;
  selectedChoiceIds = new Set();
  if (searchInput) {
    searchInput.value = "";
    searchInput.placeholder =
      currentSelectionStep === "select_flight"
        ? "Search airline or flight number..."
        : currentSelectionStep === "select_attractions"
          ? "Search attraction name or neighborhood..."
          : "Search hotel name, address, or amenity...";
  }

  if (iconEl) {
    iconEl.textContent =
      currentSelectionStep === "select_flight"
        ? "✈️"
        : currentSelectionStep === "select_attractions"
          ? "📍"
          : "🏨";
  }
  if (badge) {
    badge.textContent =
      currentSelectionStep === "select_flight"
        ? "HITL · Select Flight & Cabin Class"
        : currentSelectionStep === "select_attractions"
          ? "HITL · Select Attractions (Multi-Select)"
          : currentSelectionStep === "select_hotel"
            ? "HITL · Select Hotel & Room"
            : "Human-in-the-Loop Selection";
  }
  question.textContent = data.interrupt_question || "Choose your preferred option:";
  const confirmBtn = document.getElementById("selectConfirmBtn");
  if (confirmBtn) {
    confirmBtn.textContent =
      currentSelectionStep === "select_attractions" ? "Continue with Selected Attractions" : "Confirm Choice & Continue →";
  }

  renderStepper("selectionStepper", currentSelectionStep);
  buildFilterPills();
  filterSelectionCards();
  updatePickedSummary(null);

  section.classList.remove("hidden");
}

function hideSelection() {
  waitingForSelection = false;
  if (activePopupKind === "selection") {
    activePopupKind = null;
    hidePopupBanner();
  }
  currentSelectionStep = null;
  currentSelectionOptions = [];
  currentSelectionMulti = false;
  selectedChoiceId = null;
  selectedChoiceIds = new Set();
  document.getElementById("selectionSection").classList.add("hidden");
  document.getElementById("selectionOptions").innerHTML = "";
}

function resetWorkflow() {
  hideError();
  hideClarification();
  hideSelection();
  hideApproval();
  currentThreadId = null;
  localStorage.removeItem("travel_thread_id");
}

function renderTripMap(data) {
  const mapCard = document.getElementById("mapCard");
  const mapEl = document.getElementById("tripMap");
  if (!mapCard || !mapEl || typeof L === "undefined") return;

  const points = [];
  const dest = data.destination_coordinates || {};
  const hotel = data.selected_hotel || {};
  const attractions = (data.selected_attractions && data.selected_attractions.length)
    ? data.selected_attractions
    : (data.attraction_options || []);

  const toLatLng = (obj) => {
    if (!obj) return null;
    const c = obj.coordinates || {};
    const rawLat = c.latitude !== undefined && c.latitude !== null && c.latitude !== "" ? c.latitude : obj.latitude;
    const rawLon = c.longitude !== undefined && c.longitude !== null && c.longitude !== "" ? c.longitude : obj.longitude;
    if (rawLat === undefined || rawLat === null || rawLat === "" || rawLon === undefined || rawLon === null || rawLon === "") {
      return null;
    }
    const lat = Number(rawLat);
    const lon = Number(rawLon);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
    if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
    return [lat, lon];
  };

  const hotelPt = toLatLng(hotel);
  const destPt = toLatLng(dest);
  if (hotelPt) points.push(hotelPt);
  if (destPt) points.push(destPt);
  attractions.forEach((a) => {
    const p = toLatLng(a);
    if (p) points.push(p);
  });

  if (!points.length) {
    mapCard.classList.add("hidden");
    return;
  }

  mapCard.classList.remove("hidden");
  if (tripMapInstance) {
    tripMapInstance.remove();
    tripMapInstance = null;
  }

  tripMapInstance = L.map("tripMap").setView(points[0], 12);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: "&copy; OpenStreetMap contributors"
  }).addTo(tripMapInstance);

  if (hotelPt) {
    L.marker(hotelPt).addTo(tripMapInstance).bindPopup(`🏨 ${hotel.name || "Hotel"}`);
  }
  const routeLine = [];
  if (hotelPt) routeLine.push(hotelPt);
  attractions.forEach((a, idx) => {
    const p = toLatLng(a);
    if (!p) return;
    L.circleMarker(p, { radius: 8, color: "#38bdf8", fillColor: "#0ea5e9", fillOpacity: 0.9 })
      .addTo(tripMapInstance)
      .bindPopup(`📍 ${idx + 1}. ${a.name || "Attraction"}`);
    routeLine.push(p);
  });
  if (routeLine.length >= 2) {
    L.polyline(routeLine, { color: "#38bdf8", weight: 3, opacity: 0.75, dashArray: "6 6" }).addTo(tripMapInstance);
  }
  tripMapInstance.fitBounds(L.latLngBounds(points).pad(0.18));
  setTimeout(() => { if (tripMapInstance) tripMapInstance.invalidateSize(); }, 150);
}

function renderTripInsights(data) {
  const wrapper = document.getElementById("tripInsightsSection");
  if (!wrapper) return;
  let hasAny = false;

  // Reveal wrapper BEFORE initializing Leaflet so map container has non-zero layout dimensions.
  wrapper.classList.remove("hidden");
  try {
    renderTripMap(data);
    const mapCardEl = document.getElementById("mapCard");
    if (mapCardEl && !mapCardEl.classList.contains("hidden")) hasAny = true;
  } catch (err) {
    console.warn("Map render skipped:", err);
    const mapCardEl = document.getElementById("mapCard");
    if (mapCardEl) mapCardEl.classList.add("hidden");
  }

  const valSec = document.getElementById("validationSection");
  const valHead = document.getElementById("validationHeading");
  const valBody = document.getElementById("validationBody");
  const report = data.validation_results || {};
  if (valSec && valBody && report.status) {
    hasAny = true;
    valSec.classList.remove("hidden");
    valHead.textContent = `Validation Status: ${report.status}`;
    valBody.innerHTML = "";
    const meta = document.createElement("div");
    meta.style.fontSize = "0.8rem";
    meta.style.color = "#94a3b8";
    meta.textContent = `Checks run: ${(report.checks_run || []).join(", ") || "none"} | Skipped: ${(report.checks_skipped || []).join(", ") || "none"}`;
    valBody.appendChild(meta);
    (report.issues || []).forEach((issue) => {
      const div = document.createElement("div");
      div.className = `validation-issue ${issue.severity || "warning"}`;
      div.textContent = `[${(issue.severity || "warning").toUpperCase()}] (${issue.agent || "critic"}) ${issue.message || ""}`;
      valBody.appendChild(div);
    });
  } else if (valSec) {
    valSec.classList.add("hidden");
  }

  const bSec = document.getElementById("budgetBadgesSection");
  const bBody = document.getElementById("budgetBadgesBody");
  const bCats = (data.budget_results_data || {}).categories || [];
  if (bSec && bBody && bCats.length) {
    hasAny = true;
    bSec.classList.remove("hidden");
    bBody.innerHTML = "";
    bCats.forEach((cat) => {
      const card = document.createElement("div");
      card.className = "price-badge-card";
      const t = document.createElement("div");
      t.style.fontWeight = "700";
      t.textContent = (cat.category || "").toUpperCase();
      const val = document.createElement("div");
      val.textContent = cat.amount != null ? formatAmount(cat.amount, cat.currency) : "Unavailable";
      const pill = document.createElement("span");
      pill.className = `price-type-pill ${cat.price_type || "unavailable"}`;
      pill.textContent = (cat.price_type || "unavailable").replace("_", " ");
      const src = document.createElement("div");
      src.style.fontSize = "0.72rem";
      src.style.color = "#94a3b8";
      src.textContent = cat.source ? `Source: ${cat.source}` : "";
      card.appendChild(t);
      card.appendChild(val);
      card.appendChild(pill);
      card.appendChild(src);
      bBody.appendChild(card);
    });
  } else if (bSec) {
    bSec.classList.add("hidden");
  }

  const sSec = document.getElementById("sourcesSection");
  const sList = document.getElementById("sourcesList");
  const urls = [];
  ((data.price_research_results || {}).items || []).forEach((item) => {
    (item.sources || []).forEach((s) => {
      if (typeof s.url === "string" && /^https?:\/\//i.test(s.url)) {
        urls.push({ label: `${item.item}: ${s.domain || s.url}`, url: s.url, ts: s.retrieved_at || "" });
      }
    });
  });
  if (data.selected_hotel && typeof data.selected_hotel.booking_url === "string" && /^https?:\/\//i.test(data.selected_hotel.booking_url)) {
    urls.push({ label: `Hotel: ${data.selected_hotel.name || "Booking Link"}`, url: data.selected_hotel.booking_url, ts: data.selected_hotel.retrieved_at || "" });
  }
  if (sSec && sList && urls.length) {
    hasAny = true;
    sSec.classList.remove("hidden");
    sList.innerHTML = "";
    urls.forEach((u) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = u.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = u.label;
      li.appendChild(a);
      if (u.ts) {
        const span = document.createElement("span");
        span.style.color = "#94a3b8";
        span.textContent = ` (${u.ts})`;
        li.appendChild(span);
      }
      sList.appendChild(li);
    });
  } else if (sSec) {
    sSec.classList.add("hidden");
  }

  wrapper.classList.toggle("hidden", !hasAny);
}

function handleWorkflowResponse(data) {
  showWorkflow(data);
  renderTripInsights(data);

  if (data.requires_clarification) {
    hideSelection();
    hideApproval();
    showClarification(data);
  } else if (data.requires_selection) {
    hideClarification();
    hideApproval();
    showSelection(data);
  } else if (data.requires_approval) {
    hideClarification();
    hideSelection();
    showResult(data.itinerary || data.answer, data.thread_id, true);
    showApproval(data);
  } else {
    hideClarification();
    hideSelection();
    hideApproval();
    showResult(data.answer, data.thread_id, false);
    currentThreadId = null;
    localStorage.removeItem("travel_thread_id");
  }
}

function showApproval(data) {
  waitingForApproval = true;
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  const changeFlightBtn = document.getElementById("changeFlightBtn");
  const changeAttractionsBtn = document.getElementById("changeAttractionsBtn");
  const changeHotelBtn = document.getElementById("changeHotelBtn");

  const used = Number(data.revision_attempts || 0);
  const maxRev = Number(data.max_revisions || 2);
  const basePrompt = data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";
  approvalRequest.textContent = used > 0
    ? `${basePrompt} (Revision ${used}/${maxRev} completed; ${Math.max(0, maxRev - used)} feedback revision(s) left before finalizing.)`
    : `${basePrompt} (Up to ${maxRev} feedback revisions available before finalizing.)`;
  if (changeFlightBtn) {
    changeFlightBtn.classList.toggle("hidden", !data.can_change_flight);
  }
  if (changeAttractionsBtn) {
    changeAttractionsBtn.classList.toggle("hidden", !data.can_change_attractions);
  }
  if (changeHotelBtn) {
    changeHotelBtn.classList.toggle("hidden", !data.can_change_hotel);
  }
  section.classList.remove("hidden");
}

function hideApproval() {
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function restorePendingThread() {
  if (!currentThreadId) return;
  if (authEnabled && !accessToken) return;
  try {
    const res = await fetch(`/api/travel/status/${encodeURIComponent(currentThreadId)}`, {
      method: "GET",
      headers: authHeaders()
    });
    if (!res.ok) {
      currentThreadId = null;
      localStorage.removeItem("travel_thread_id");
      return;
    }
    const data = await res.json();
    if (data && data.success) {
      handleWorkflowResponse(data);
    }
  } catch (_err) {
    // Ignore transient reload restore errors.
  }
}

async function initAuth() {
  try {
    const res = await fetch("/api/auth/config");
    const cfg = await res.json();
    authEnabled = Boolean(cfg.enabled);
    if (!authEnabled || typeof window.supabase === "undefined") {
      await restorePendingThread();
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
    await restorePendingThread();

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

  if (waitingForApproval || waitingForSelection || waitingForClarification) {
    showError("Please complete the current step (or click Cancel & Start Over) before starting another plan.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  // Start each new travel plan on a fresh thread instead of reusing a completed thread_id.
  currentThreadId = null;
  localStorage.removeItem("travel_thread_id");

  setLoading(true, "draft");

  try {
    const response = await fetch("/api/travel", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        message: message,
        thread_id: null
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

async function submitClarification() {
  hideError();

  if (!currentThreadId || !waitingForClarification) {
    showError("No clarification step is currently active.");
    return;
  }

  const inputs = Array.from(document.querySelectorAll("#clarifyFields input"));
  const details = {};
  for (const inp of inputs) {
    const val = inp.value.trim();
    if (inp.dataset.required === "true" && !val) {
      showError(`Please fill in "${inp.dataset.label || inp.name}" to continue.`);
      inp.focus();
      return;
    }
    if (val) {
      details[inp.name] = val;
    }
  }

  setLoading(true, "approval");
  try {
    const response = await fetch("/api/travel/clarify", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        thread_id: currentThreadId,
        details: details
      })
    });
    const data = await response.json();
    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Could not submit trip details.");
    }
    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

async function submitSelection() {
  hideError();

  if (!currentThreadId || !waitingForSelection) {
    showError("No selection step is currently active.");
    return;
  }

  let payloadBody;
  if (currentSelectionMulti) {
    const picked = Array.from(selectedChoiceIds);
    if (!picked.length) {
      showError("Please select at least one attraction to continue.");
      return;
    }
    payloadBody = { thread_id: currentThreadId, choice_ids: picked };
  } else {
    const choiceVal =
      selectedChoiceId ||
      (document.querySelector('input[name="hitl_choice"]:checked') || {}).value;
    if (!choiceVal) {
      showError("Please select one option card first.");
      return;
    }
    payloadBody = { thread_id: currentThreadId, choice_id: choiceVal };
  }

  setLoading(true, "approval");
  try {
    const response = await fetch("/api/travel/select", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(payloadBody)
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
  await submitApprovalAction(approved ? "approve" : "revise");
}

async function submitApprovalAction(action) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const approved = action === "approve";
  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (action === "revise" && !feedback) {
    showError("Please enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, action === "revise" ? "revise" : (action === "approve" ? "approve" : "approval"));

  try {
    const response = await fetch("/api/travel/approve", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        action: action,
        feedback: feedback
      })
    });

    const rawText = await response.text();
    let data = {};
    try {
      data = rawText ? JSON.parse(rawText) : {};
    } catch (_parseErr) {
      throw new Error(`Server returned invalid response (HTTP ${response.status}).`);
    }

    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || `Could not resume the travel workflow (HTTP ${response.status}).`);
    }

    document.getElementById("approvalFeedback").value = "";
    handleWorkflowResponse(data);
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

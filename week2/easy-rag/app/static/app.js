const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
const MAX_DOCUMENT_BYTES = 64 * 1024;
const MAX_HISTORY_MESSAGES = 61;
const IMAGE_DATA_URL = /^data:image\/(?:png|jpeg|webp);base64,/;
const OFFLINE_MESSAGE = "Could not reach the server. Check that the app is running and try again.";
const MODE_HELP = {
  baseline: "Receive the complete reply when it is ready.",
  advanced: "Watch the reply appear as the model sends it.",
  best: "Stream replies and attach an image when using a vision-capable model.",
};

function inputTokensOf(usage) {
  const counts = usage ?? {};
  return counts.prompt_tokens ?? counts.input_tokens ?? null;
}

function formatInputComparison(previous, current) {
  const difference = current - previous;
  const change = difference === 0 ? "no change" : `${difference > 0 ? "+" : ""}${difference}`;
  return `Previous turn: ${previous} → ${current} (${change})`;
}

async function readEventStream(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  let reachedEnd = false;

  try {
    while (!reachedEnd) {
      const { value, done } = await reader.read();
      reachedEnd = done;
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });

      let delimiter = /\r?\n\r?\n/.exec(buffer);
      while (delimiter) {
        const frame = buffer.slice(0, delimiter.index);
        buffer = buffer.slice(delimiter.index + delimiter[0].length);
        let eventName = "message";
        const data = [];

        for (const line of frame.split(/\r?\n/)) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }

        if (data.length) {
          onEvent(eventName, JSON.parse(data.join("\n")));
          if (eventName === "done") finished = true;
        }
        delimiter = /\r?\n\r?\n/.exec(buffer);
      }
    }

    if (!finished) throw new Error("The response stream ended before the reply was complete.");
  } finally {
    if (!reachedEnd) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("The image could not be read. Choose it again and retry."));
    reader.readAsDataURL(file);
  });
}

function messageContent(element, content) {
  if (typeof content === "string") {
    element.textContent = content;
    return;
  }

  if (!Array.isArray(content)) return;

  for (const part of content) {
    if (part.type === "text") {
      const text = document.createElement("p");
      text.textContent = part.text;
      element.append(text);
    } else if (part.type === "image_url" && IMAGE_DATA_URL.test(part.image_url?.url ?? "")) {
      const image = document.createElement("img");
      image.src = part.image_url.url;
      image.alt = "Attached image";
      element.append(image);
    }
  }
}

function messageElement(role, content, elementName) {
  const row = document.createElement(elementName);
  const label = document.createElement("h3");
  const body = document.createElement("div");
  const labels = { system: "System", user: "User", assistant: "Assistant" };
  row.className = "message";
  row.dataset.role = role;
  label.textContent = labels[role] ?? role;
  body.className = "message-body";
  messageContent(body, content);
  row.append(label, body);
  return { row, body };
}

function documentLink(url, label) {
  const match = typeof url === "string" && /^\/static\/documents\/[\da-f-]{36}\/[\da-f-]{36}\/(?:original\.(?:pdf|txt|md)|converted\.md)$/i.test(url);
  if (!match) return document.createTextNode(label);

  const link = document.createElement("a");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = label;
  return link;
}

function appendRagEvidence(row, sources, usage) {
  if (sources == null) return;
  const section = document.createElement("section");
  section.className = "rag-sources-section";
  if (sources.length) {
    section.dataset.ragSources = "";
    const title = document.createElement("h4");
    title.textContent = "Retrieved sources";
    const list = document.createElement("ul");
    for (const source of sources) {
      const item = document.createElement("li");
      const summary = document.createElement("summary");
      summary.textContent = `Chunk ${source.chunk_number} · Cosine similarity ${source.similarity.toFixed(4)}`;
      const chunk = document.createElement("p");
      chunk.textContent = source.chunk;
      const details = document.createElement("details");
      details.append(summary, chunk);
      item.append(documentLink(source.doc_url, source.title), details);
      list.append(item);
    }
    section.append(title, list);
  } else {
    section.dataset.ragNoSources = "";
    section.textContent = "No chunks passed the similarity threshold.";
  }

  const counts = document.createElement("p");
  counts.className = "rag-turn-usage";
  counts.dataset.ragUsage = "";
  if (usage) {
    const input = inputTokensOf(usage) ?? "—";
    const output = usage.completion_tokens ?? usage.output_tokens ?? "—";
    counts.textContent = `Tokens · Input ${input} · Output ${output} · Total ${usage.total_tokens ?? "—"}`;
  } else {
    counts.textContent = sources.length ? "Token usage unavailable." : "No model call.";
  }
  row.append(section, counts);
}

document.addEventListener("DOMContentLoaded", () => {
  const elements = {};
  for (const element of document.querySelectorAll("[id]")) elements[element.id] = element;

  const markdown = window.markdownit?.({ html: false, breaks: true }).disable("image");
  let history = [];
  let activeTurn = null;
  let previousInputTokens = null;
  const assistants = new Map();
  let assistantBusy = true;

  function setStatus(message, error = false) {
    elements.status.textContent = message;
    elements.status.classList.toggle("is-error", error);
  }

  function setAssistantStatus(message, error = false) {
    const status = elements["assistant-status"];
    status.textContent = message;
    status.classList.toggle("is-error", error);
  }

  function selectedAssistant() {
    return assistants.get(elements.assistant.value);
  }

  function updateAssistantControls() {
    const selection = selectedAssistant();
    const busy = assistantBusy || activeTurn !== null;
    for (const id of ["assistant", "new-assistant", "assistant-fields", "assistant-document", "attach-document"]) {
      elements[id].disabled = busy;
    }

    const documents = selection?.documents || [];
    const documentCount = documents.length;
    const documentName = elements["active-document"];
    documentName.hidden = !selection || documentCount === 0;
    documentName.textContent = documentCount > 0
      ? `Ingested documents: ${documentCount}`
      : "No documents ingested";

    renderIngestedDocuments(documents);
    elements["document-form"].hidden = !selection;

    const canChat = !busy && (!selection || documents.length > 0);
    elements.prompt.disabled = !canChat;
    elements.send.disabled = !canChat;
  }

  function renderIngestedDocuments(documents) {
    const list = elements["ingested-documents"];
    list.hidden = documents.length === 0;
    list.replaceChildren(...documents.map((doc) => {
      const item = document.createElement("li");
      item.append(
        documentLink(doc.doc_url, doc.filename), " · ",
        documentLink(doc.md_url, "Markdown"), ` · ${doc.chunk_count} chunks`,
      );
      return item;
    }));
  }

  function renderAssistants(selectedId = elements.assistant.value) {
    const options = [new Option("Normal chat", "")];
    for (const assistant of assistants.values()) {
      const docCount = (assistant.documents || []).length;
      const label = assistant.name + (docCount > 0 ? ` (${docCount} docs)` : "");
      options.push(new Option(label, assistant.id));
    }
    elements.assistant.replaceChildren(...options);
    elements.assistant.value = assistants.has(selectedId) ? selectedId : "";
    updateAssistantControls();
  }

  function toggleAssistantForm(open) {
    elements["assistant-form"].hidden = !open;
    elements["new-assistant"].setAttribute("aria-expanded", String(open));
    if (open) elements["assistant-name"].focus();
  }

  async function requestAssistant(path, options) {
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      throw new Error(OFFLINE_MESSAGE);
    }
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data?.detail ?? data?.message;
      throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status}).`);
    }
    if (!data) throw new Error("The server returned no assistant data.");
    return data;
  }

  async function loadAssistants() {
    setAssistantStatus("Loading assistants…");
    try {
      const { assistants: saved } = await requestAssistant("/api/assistants");
      for (const assistant of saved) {
        // Ensure documents array exists
        assistant.documents = assistant.documents || [];
        assistants.set(assistant.id, assistant);
      }
      renderAssistants();
      setAssistantStatus("");
    } catch (error) {
      setAssistantStatus(`Could not load assistants. ${error.message}`, true);
    } finally {
      assistantBusy = false;
      updateAssistantControls();
    }
  }

  async function createAssistant(event) {
    event.preventDefault();
    if (assistantBusy || activeTurn) return;

    const name = elements["assistant-name"].value.trim();
    const systemPrompt = elements["system-prompt"].value;
    const template = elements["prompt-template"].value;
    if (!name || !systemPrompt.trim()) {
      setAssistantStatus("Enter a name and a system prompt.", true);
      return;
    }
    if (!template.includes("{context}") || !template.includes("{user_input}")) {
      setAssistantStatus("Include {context} and {user_input} in the prompt template.", true);
      elements["prompt-template"].focus();
      return;
    }

    let created = false;
    assistantBusy = true;
    updateAssistantControls();
    setAssistantStatus("Creating assistant…");
    try {
      const saved = await requestAssistant("/api/assistants", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, system_prompt: systemPrompt, prompt_template: template }),
      });
      saved.documents = [];
      assistants.set(saved.id, saved);
      renderAssistants(saved.id);
      elements["assistant-document"].value = "";
      elements["assistant-form"].reset();
      toggleAssistantForm(false);
      resetChat({ focusPrompt: false, announcement: "" });
      setAssistantStatus("Assistant created. Upload documents to start chatting with RAG.");
      created = true;
    } catch (error) {
      setAssistantStatus(error.message, true);
    } finally {
      assistantBusy = false;
      updateAssistantControls();
      if (created) elements["assistant-document"].focus();
    }
  }

  async function ingestDocuments(event) {
    event.preventDefault();
    const selection = selectedAssistant();
    const files = elements["assistant-document"].files;
    if (!selection || files.length === 0 || assistantBusy || activeTurn) return;

    if (files.length > 8 || Array.from(files).some((file) => file.size > 2 * 1024 * 1024)) {
      setAssistantStatus("Choose up to eight documents, at most 2 MiB each.", true);
      return;
    }

    const fileCount = files.length;
    let ingested = false;
    assistantBusy = true;
    updateAssistantControls();
    setAssistantStatus(`Indexing ${fileCount} document(s)…`);
    try {
      const formData = new FormData();
      for (const file of files) formData.append("files", file);
      const id = encodeURIComponent(selection.id);
      const saved = await requestAssistant(`/api/assistants/${id}/documents`, {
        method: "POST",
        body: formData,
      });
      assistants.set(saved.id, saved);
      renderAssistants(saved.id);
      elements["assistant-document"].value = "";
      setAssistantStatus(`Indexed ${fileCount} document(s).`);
      ingested = true;
    } catch (error) {
      setAssistantStatus(error.message, true);
    } finally {
      assistantBusy = false;
      updateAssistantControls();
      if (ingested) elements.prompt.focus();
    }
  }

  function clearImage() {
    elements.image.value = "";
    elements["remove-image"].hidden = true;
  }

  function updateMode() {
    const documentAssistant = Boolean(selectedAssistant());
    const vision = elements.mode.querySelector('option[value="best"]');
    vision.disabled = documentAssistant;
    if (documentAssistant && elements.mode.value === "best") elements.mode.value = "advanced";
    const mode = elements.mode.value;
    elements["image-controls"].hidden = mode !== "best";
    elements["mode-help"].textContent = MODE_HELP[mode];
    if (mode !== "best") clearImage();
  }

  function setBusy(busy) {
    for (const id of ["mode", "image", "remove-image"]) {
      elements[id].disabled = busy;
    }
    elements.transcript.setAttribute("aria-busy", String(busy));
    updateAssistantControls();
  }

  function scrollChat() {
    elements.transcript.scrollTop = elements.transcript.scrollHeight;
  }

  function renderUsage(usage, {
    unavailableMessage = "The provider did not return token usage.",
    previousTokens = null,
  } = {}) {
    const counts = usage ?? {};
    const input = inputTokensOf(counts);
    const output = counts.completion_tokens ?? counts.output_tokens;
    const total = counts.total_tokens;
    elements["input-tokens"].textContent = input ?? "—";
    elements["output-tokens"].textContent = output ?? "—";
    elements["total-tokens"].textContent = total ?? "—";
    const compare = elements["input-compare"];
    if (input != null && previousTokens != null) {
      compare.textContent = formatInputComparison(previousTokens, input);
      compare.hidden = false;
    } else {
      compare.textContent = "";
      compare.hidden = true;
    }
    elements["usage-status"].hidden = [input, output, total].some((count) => count != null);
    elements["usage-status"].textContent = unavailableMessage;
  }

  function renderRequest(request) {
    const messages = request?.messages ?? [];
    const list = elements["context-messages"];
    list.replaceChildren(...messages.map(({ role, content }) => messageElement(role, content, "li").row));
    list.hidden = !messages.length;
    elements["context-empty"].hidden = Boolean(request);
    elements.model.hidden = !request?.model;
    elements.model.textContent = request?.model ? String(request.model) : "";
    elements["request-details"].hidden = !request;
    elements["request-json"].textContent = request
      ? JSON.stringify(request, (_key, value) => {
          if (typeof value === "string" && IMAGE_DATA_URL.test(value)) return "[image data omitted]";
          return value;
        }, 2)
      : "";
  }

  function resetChat({ focusPrompt = true, announcement = "Chat reset." } = {}) {
    activeTurn?.abort();
    activeTurn = null;
    history = [];
    elements.transcript.replaceChildren(elements["chat-empty"]);
    elements["chat-empty"].hidden = false;
    elements.prompt.value = "";
    elements["request-details"].open = false;
    clearImage();
    previousInputTokens = null;
    renderRequest(null);
    renderUsage(null, { unavailableMessage: "Token usage appears when the provider returns it." });
    updateMode();
    setBusy(false);
    setStatus(announcement);
    if (focusPrompt) elements.prompt.focus();
  }

  function selectImage() {
    const file = elements.image.files[0];
    if (file && (!IMAGE_TYPES.includes(file.type) || file.size > MAX_IMAGE_BYTES || file.size === 0)) {
      clearImage();
      setStatus("Choose a PNG, JPEG or WebP image up to 4 MiB.", true);
      return;
    }
    elements["remove-image"].hidden = !file;
    setStatus("");
  }

  function recentHistory() {
    // The server accepts at most MAX_HISTORY_MESSAGES messages; history holds
    // complete user/assistant pairs, so keep the newest whole turns.
    if (history.length <= MAX_HISTORY_MESSAGES - 1) return history;
    return history.slice(history.length - (MAX_HISTORY_MESSAGES - 1));
  }

  async function submitMessage(event) {
    event.preventDefault();
    const selection = selectedAssistant();
    if (activeTurn || assistantBusy) return;

    const documents = selection?.documents || [];
    if (selection && documents.length === 0) {
      setStatus("Upload a document to start chatting.", true);
      elements.prompt.focus();
      return;
    }

    const text = elements.prompt.value.trim();
    if (!text) {
      setStatus("Enter a message to continue.", true);
      elements.prompt.focus();
      return;
    }

    const mode = elements.mode.value;
    const image = mode === "best" ? elements.image.files[0] : null;
    const turn = new AbortController();
    activeTurn = turn;
    const stream = mode !== "baseline";
    const user = { role: "user", content: text };
    const userMessage = messageElement("user", text, "article");
    const assistant = messageElement("assistant", "", "article");
    let answer = "";
    let usage = null;
    let receivedContext = false;
    let sources = null;
    setBusy(true);
    setStatus("Waiting for the model…");

    try {
      if (image) {
        const url = await readImage(image);
        user.content = [{ type: "text", text }, { type: "image_url", image_url: { url } }];
        userMessage.body.replaceChildren();
        messageContent(userMessage.body, user.content);
      }
      if (activeTurn !== turn) return;

      elements["chat-empty"].hidden = true;
      elements.transcript.append(userMessage.row);
      scrollChat();
      const request = { messages: [...recentHistory(), user], stream };
      if (selection) request.assistant_id = selection.id;
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
        signal: turn.signal,
      });

      if (activeTurn !== turn) return;
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        if (error.request) {
          renderRequest(error.request);
          receivedContext = true;
        }
        const message = error.message ?? error.detail;
        throw new Error(typeof message === "string" ? message : `The request failed (${response.status}).`);
      }

      if (stream) {
        if (!response.body) throw new Error("The model returned no response stream.");
        await readEventStream(response.body, (name, data) => {
          if (activeTurn !== turn) return;
          if (name === "context") {
            sources = data.sources ?? null;
            renderRequest(data.request);
            receivedContext = true;
            renderUsage(null, { unavailableMessage: "Waiting for token usage from the provider." });
          } else if (name === "delta" && data.text) {
            if (!assistant.row.isConnected) {
              elements.transcript.append(assistant.row);
              setStatus("Receiving reply…");
            }
            answer += data.text;
            assistant.body.textContent = answer;
            scrollChat();
          } else if (name === "usage") {
            usage = data.usage;
            renderUsage(usage);
          } else if (name === "error") {
            throw new Error(data.message || "The response stream failed.");
          }
        });
      } else {
        const result = await response.json();
        if (activeTurn !== turn) return;
        answer = result.answer;
        usage = result.usage;
        sources = result.sources ?? null;
        renderRequest(result.request);

      }

      if (activeTurn !== turn) return;
      if (typeof answer !== "string" || !answer.trim()) throw new Error("The model returned an empty reply.");
      if (!assistant.row.isConnected) elements.transcript.append(assistant.row);
      if (markdown) {
        assistant.body.innerHTML = markdown.render(answer);
        assistant.body.classList.add("markdown");
      } else {
        assistant.body.textContent = answer;
      }

      appendRagEvidence(assistant.row, sources, usage);
      history.push(user, { role: "assistant", content: answer });
      renderUsage(usage, {
        previousTokens: previousInputTokens,
        unavailableMessage: sources?.length === 0
          ? "No chunks passed the threshold, so the chat model was skipped."
          : "The provider did not return token usage.",
      });
      previousInputTokens = inputTokensOf(usage);
      elements.prompt.value = "";
      clearImage();
      setStatus("Reply complete.");
      scrollChat();
    } catch (error) {
      if (activeTurn !== turn) return;
      const showedPartialReply = stream && assistant.row.isConnected;
      userMessage.row.remove();
      assistant.row.remove();
      elements["chat-empty"].hidden = history.length > 0;
      if (receivedContext) renderUsage(usage);
      const message = error instanceof TypeError
        ? OFFLINE_MESSAGE
        : error.message || "The request failed. Try again.";
      setStatus(showedPartialReply ? `The incomplete response was discarded. ${message}` : message, true);
    } finally {
      if (activeTurn === turn) {
        activeTurn = null;
        setBusy(false);
        if (document.activeElement === document.body) elements.prompt.focus({ preventScroll: true });
      }
    }
  }

  elements.composer.addEventListener("submit", submitMessage);
  elements.prompt.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      elements.composer.requestSubmit();
    }
  });
  elements["assistant-form"].addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      toggleAssistantForm(false);
      elements["new-assistant"].focus();
    }
  });
  elements.mode.addEventListener("change", updateMode);
  elements.image.addEventListener("change", selectImage);
  elements["remove-image"].addEventListener("click", () => {
    clearImage();
    setStatus("");
    elements.image.focus();
  });
  elements.reset.addEventListener("click", () => resetChat());
  elements.assistant.addEventListener("change", () => {
    elements["assistant-document"].value = "";
    setAssistantStatus("");
    resetChat({ focusPrompt: false, announcement: "" });
  });
  elements["new-assistant"].addEventListener("click", () => {
    toggleAssistantForm(elements["assistant-form"].hidden);
    setAssistantStatus("");
  });
  elements["assistant-form"].addEventListener("submit", createAssistant);
  elements["document-form"].addEventListener("submit", ingestDocuments);
  updateMode();
  updateAssistantControls();
  loadAssistants();
});

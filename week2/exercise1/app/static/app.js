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
    for (const id of ["assistant", "new-assistant", "assistant-fields", "document", "attach-document"]) {
      elements[id].disabled = busy;
    }

    const filename = selection?.document_filename;
    const documentName = elements["active-document"];
    documentName.hidden = !selection;
    documentName.textContent = filename ? `Active document: ${filename}` : "No document attached";
    elements["document-form"].hidden = !selection;
    const canChat = !busy && (!selection || Boolean(filename));
    elements.prompt.disabled = !canChat;
    elements.send.disabled = !canChat;
  }

  function renderAssistants(selectedId = elements.assistant.value) {
    const options = [new Option("Normal chat", "")];
    for (const assistant of assistants.values()) {
      options.push(new Option(assistant.name, assistant.id));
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
      for (const assistant of saved) assistants.set(assistant.id, assistant);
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
      assistants.set(saved.id, saved);
      renderAssistants(saved.id);
      elements.document.value = "";
      elements["assistant-form"].reset();
      toggleAssistantForm(false);
      resetChat({ focusPrompt: false, announcement: "" });
      setAssistantStatus("Assistant created. Attach a text file to start chatting.");
      created = true;
    } catch (error) {
      setAssistantStatus(error.message, true);
    } finally {
      assistantBusy = false;
      updateAssistantControls();
      if (created) elements.document.focus();
    }
  }

  async function attachDocument(event) {
    event.preventDefault();
    const selection = selectedAssistant();
    const file = elements.document.files[0];
    if (!selection || !file || assistantBusy || activeTurn) return;

    if (file.size === 0) {
      setAssistantStatus("Choose a non-empty plain-text document.", true);
      return;
    }
    if (file.size > MAX_DOCUMENT_BYTES) {
      setAssistantStatus(`The document must be ${MAX_DOCUMENT_BYTES / 1024} KiB or smaller.`, true);
      return;
    }

    let attached = false;
    assistantBusy = true;
    updateAssistantControls();
    setAssistantStatus("Attaching document…");
    try {
      const id = encodeURIComponent(selection.id);
      const filename = encodeURIComponent(file.name);
      const saved = await requestAssistant(`/api/assistants/${id}/document?filename=${filename}`, {
        method: "PUT",
        headers: { "Content-Type": "text/plain; charset=utf-8" },
        body: file,
      });
      assistants.set(saved.id, saved);
      elements.document.value = "";
      resetChat({ focusPrompt: false, announcement: "" });
      setAssistantStatus("Document attached.");
      attached = true;
    } catch (error) {
      setAssistantStatus(error.message, true);
    } finally {
      assistantBusy = false;
      updateAssistantControls();
      if (attached) elements.prompt.focus();
    }
  }

  function clearImage() {
    elements.image.value = "";
    elements["remove-image"].hidden = true;
  }

  function updateMode() {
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
    if (activeTurn || assistantBusy || (selection && !selection.document_filename)) return;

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

      history.push(user, { role: "assistant", content: answer });
      renderUsage(usage, { previousTokens: previousInputTokens });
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
    elements.document.value = "";
    setAssistantStatus("");
    resetChat({ focusPrompt: false, announcement: "" });
  });
  elements["new-assistant"].addEventListener("click", () => {
    toggleAssistantForm(elements["assistant-form"].hidden);
    setAssistantStatus("");
  });
  elements["assistant-form"].addEventListener("submit", createAssistant);
  elements["document-form"].addEventListener("submit", attachDocument);
  updateMode();
  updateAssistantControls();
  loadAssistants();
});

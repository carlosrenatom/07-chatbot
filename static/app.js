// Chat do atendimento: envia a pergunta, mostra a resposta com a fonte
// e permite avaliar cada resposta como útil ou não.
const sessionId = localStorage.getItem("chat_session_id") || (() => {
  const id = "sess-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
  localStorage.setItem("chat_session_id", id);
  return id;
})();

const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");

function addMessage(role, text, source, messageId) {
  const div = document.createElement("div");
  div.className = "message " + role;
  div.textContent = text;
  if (source) {
    const cite = document.createElement("span");
    cite.className = "source";
    cite.textContent = "Fonte: " + source;
    div.appendChild(cite);
  }
  if (role === "assistant" && messageId) {
    const fb = document.createElement("div");
    fb.className = "feedback";
    const yes = document.createElement("button");
    yes.type = "button";
    yes.textContent = "Útil";
    yes.onclick = () => sendFeedback(messageId, true, fb);
    const no = document.createElement("button");
    no.type = "button";
    no.textContent = "Não útil";
    no.onclick = () => sendFeedback(messageId, false, fb);
    fb.append(yes, no);
    div.appendChild(fb);
  }
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function sendFeedback(messageId, useful, container) {
  await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, useful }),
  });
  container.textContent = useful ? "Obrigado pelo feedback!" : "Obrigado! Vamos melhorar essa resposta.";
}

async function sendMessage(text) {
  addMessage("user", text);
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: text, session_id: sessionId }),
  });
  const data = await res.json();
  addMessage("assistant", data.answer, data.source, data.message_id);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  sendMessage(text);
});

document.querySelectorAll(".suggestions button").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.q));
});

async function loadHistory() {
  const res = await fetch("/api/history/" + encodeURIComponent(sessionId));
  if (!res.ok) return;
  const history = await res.json();
  if (history.length === 0) {
    addMessage("assistant", "Olá! Sou o assistente da Loja Exemplo. Posso ajudar com pedidos, entrega, troca, pagamento, garantia ou conta. O que você precisa?");
  } else {
    history.forEach((m) => addMessage(m.role, m.content, m.source, m.role === "assistant" ? m.id : null));
  }
}

loadHistory();

const waiting = document.querySelector("#waiting");
const candidateCard = document.querySelector("#candidate");
const ref = document.querySelector("#ref");
const verse = document.querySelector("#verse");
const asr = document.querySelector("#asr");
const connection = document.querySelector("#connection");
const status = document.querySelector("#status");
const approve = document.querySelector("#approve");
const reject = document.querySelector("#reject");

function render(state) {
  const candidate = state && state.candidate;
  waiting.classList.toggle("hidden", Boolean(candidate));
  candidateCard.classList.toggle("hidden", !candidate);
  if (!candidate) return;
  ref.textContent = candidate.ref || "Неизвестная ссылка";
  verse.textContent = candidate.verse || "";
  asr.textContent = candidate.asr || candidate.detected_text || "";
  status.textContent = "";
}

async function decide(action) {
  approve.disabled = true;
  reject.disabled = true;
  status.textContent = action === "approve" ? "Отправляю в Holyrics…" : "Отклоняю…";
  try {
    const response = await fetch(`/api/${action}`, { method: "POST" });
    const result = await response.json();
    if (!result.ok) throw new Error(result.reason || "Ошибка");
    status.textContent = action === "approve" ? "Отправлено" : "Отклонено";
  } catch (error) {
    status.textContent = `Ошибка: ${error.message}`;
  } finally {
    approve.disabled = false;
    reject.disabled = false;
  }
}

approve.addEventListener("click", () => decide("approve"));
reject.addEventListener("click", () => decide("reject"));

const events = new EventSource("/operator-events");
events.onopen = () => { connection.textContent = "Телефон подключён"; };
events.onmessage = (event) => {
  try { render(JSON.parse(event.data)); }
  catch { connection.textContent = "Ошибка данных"; }
};
events.onerror = () => { connection.textContent = "Переподключение…"; };

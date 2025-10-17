import os
import requests
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Zenix AI Chat")

# --------------------------
# CORS
# --------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# Hugging Face Token (from Railway or local environment variable)
# --------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("❌ Missing Hugging Face API token. Please set HF_TOKEN in Railway or local environment variables.")
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

# --------------------------
# Model configuration (verified working public models)
# --------------------------
MODELS = {
    "reasoning": "deepseek-ai/DeepSeek-R1:novita",           # Main reasoning engine
    "chat": "microsoft/DialoGPT-medium",                     # Conversational
    "qa": "deepset/roberta-base-squad2",                     # Question answering
    "summarizer": "facebook/bart-large-cnn",                 # Summarization
    "translator": "Helsinki-NLP/opus-mt-en-fr",              # Translation
    "creative": "gpt2",                                      # Creative text
    "code": "bigcode/starcoderbase-1b",                      # Code model
    "logic": "tiiuae/falcon-7b-instruct",                    # Logical reasoning
    "general": "bigscience/bloomz-560m",                     # General chat
    "insight": "databricks/dolly-v2-3b"                      # Instruction-following
}

# --------------------------
# Query Functions
# --------------------------
def query_text_model(model_id: str, prompt: str) -> str:
    """Query standard Hugging Face text generation models."""
    payload = {"inputs": prompt}
    try:
        response = requests.post(
            f"https://api-inference.huggingface.co/models/{model_id}",
            headers=HEADERS, json=payload, timeout=90
        )
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and "generated_text" in result[0]:
                return result[0]["generated_text"]
            elif isinstance(result, dict) and "generated_text" in result:
                return result["generated_text"]
            else:
                return str(result)[:500]
        else:
            return f"[{model_id} failed: {response.status_code}]"
    except Exception as e:
        return f"[{model_id} error: {str(e)}]"


def query_deepseek(prompt: str) -> str:
    """Query DeepSeek-R1 reasoning model."""
    url = "https://router.huggingface.co/v1/chat/completions"
    payload = {
        "model": "deepseek-ai/DeepSeek-R1:novita",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    }
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        else:
            return f"[DeepSeek-R1 failed: {response.status_code}]"
    except Exception as e:
        return f"[DeepSeek-R1 error: {str(e)}]"


# --------------------------
# Zenix combined reply
# --------------------------
def zenix_reply(user_message: str) -> str:
    responses = {}
    responses["🧠 DeepSeek-R1"] = query_deepseek(user_message)

    # Add supporting models
    for label, model_id in MODELS.items():
        if label != "reasoning":
            responses[f"🤖 {label.capitalize()}"] = query_text_model(model_id, user_message)

    final_output = "\n\n".join([f"{k}: {v}" for k, v in responses.items()])
    return final_output


# --------------------------
# Frontend HTML (UI preserved)
# --------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Zenix AI Chat</title>
<style>
body {
    margin: 0;
    height: 100vh;
    overflow: hidden;
    font-family: 'Poppins', sans-serif;
    background: radial-gradient(circle at top left, #1a0033, #000814, #001f3f);
    color: #fff;
}
body::before {
    content: '';
    position: absolute;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 30%, #5b00ff40, transparent 60%),
                radial-gradient(circle at 70% 70%, #00ffcc40, transparent 60%);
    animation: moveBG 15s ease-in-out infinite alternate;
    filter: blur(80px);
    z-index: -1;
}
@keyframes moveBG {
    0% { transform: translate(-10%, -10%) scale(1.1); }
    100% { transform: translate(10%, 10%) scale(1.3); }
}
.chat-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-end;
    height: 100vh;
    width: 100%;
    padding-bottom: 50px;
    backdrop-filter: blur(10px);
    background: rgba(0, 0, 0, 0.3);
}
#bg-upload {
    position: absolute;
    top: 20px;
    right: 20px;
    background: #222;
    border: 1px solid #555;
    color: #fff;
    padding: 8px 16px;
    border-radius: 12px;
    cursor: pointer;
    font-size: 14px;
    transition: all 0.3s ease;
}
#bg-upload:hover { background: #444; }
.chat-container {
    width: 90%;
    max-width: 700px;
    background: rgba(15, 15, 30, 0.8);
    border-radius: 20px;
    box-shadow: 0 0 40px rgba(0,0,0,0.7);
    display: flex;
    flex-direction: column;
    overflow: hidden;
}
#chat-box {
    height: 550px;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 15px;
}
.user-msg {
    align-self: flex-end;
    background: linear-gradient(135deg, #00c853, #00e676);
    color: black;
    padding: 12px 18px;
    border-radius: 20px 20px 0 20px;
    max-width: 75%;
    box-shadow: 0 0 10px #00e67650;
    animation: floatUp 0.4s ease;
}
.zenix-msg {
    align-self: flex-start;
    background: linear-gradient(135deg, #3f51b5, #1a237e);
    color: #fff;
    padding: 12px 18px;
    border-radius: 20px 20px 20px 0;
    max-width: 80%;
    box-shadow: 0 0 10px #3f51b550;
    animation: floatUp 0.4s ease;
    white-space: pre-wrap;
}
@keyframes floatUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}
#input-container {
    display: flex;
    padding: 10px;
    border-top: 1px solid #333;
    background: rgba(0,0,0,0.6);
}
#user-input {
    flex: 1;
    padding: 12px;
    border-radius: 15px;
    border: none;
    outline: none;
    font-size: 16px;
    background: #111;
    color: #fff;
}
#send-btn {
    padding: 12px 20px;
    margin-left: 10px;
    border: none;
    border-radius: 15px;
    background: linear-gradient(135deg, #00e676, #00bfa5);
    color: #000;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.3s ease;
}
#send-btn:hover { transform: scale(1.05); }
.typing { color: #aaa; font-style: italic; }
#output-glow {
    text-align: center;
    margin-top: 10px;
    font-size: 18px;
    color: #00ffc3;
    text-shadow: 0 0 10px #00ffc3, 0 0 20px #00a3a3;
    animation: pulseGlow 2s infinite alternate;
}
@keyframes pulseGlow {
    from { opacity: 0.7; text-shadow: 0 0 10px #00ffc3; }
    to { opacity: 1; text-shadow: 0 0 30px #00fff6; }
}
</style>
</head>
<body>
<input type="file" id="bg-upload" accept="image/*" title="Upload custom background">
<div class="chat-wrapper">
    <div class="chat-container">
        <div id="chat-box"></div>
        <div id="input-container">
            <input type="text" id="user-input" placeholder="Type your message..." onkeydown="if(event.key==='Enter') sendMessage()">
            <button id="send-btn" onclick="sendMessage()">Send</button>
        </div>
    </div>
    <div id="output-glow">Zenix: Ready for connection.</div>
</div>

<script>
const upload = document.getElementById("bg-upload");
upload.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
        document.body.style.background = `url(${event.target.result}) no-repeat center center fixed`;
        document.body.style.backgroundSize = "cover";
    };
    reader.readAsDataURL(file);
});

async function sendMessage() {
    const input = document.getElementById("user-input");
    const chatBox = document.getElementById("chat-box");
    const message = input.value.trim();
    if (!message) return;

    const userDiv = document.createElement("div");
    userDiv.className = "user-msg";
    userDiv.textContent = message;
    chatBox.appendChild(userDiv);

    const typingDiv = document.createElement("div");
    typingDiv.className = "zenix-msg typing";
    typingDiv.textContent = "Zenix is computing...";
    chatBox.appendChild(typingDiv);

    input.value = "";
    chatBox.scrollTop = chatBox.scrollHeight;

    const response = await fetch("/zenix/chat", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message})
    });
    const data = await response.json();

    typingDiv.classList.remove("typing");
    typingDiv.className = "zenix-msg";
    typingDiv.textContent = data.reply;
    chatBox.scrollTop = chatBox.scrollHeight;

    document.getElementById("output-glow").textContent = "Zenix: Response Generated";
}
</script>
</body>
</html>"""


# --------------------------
# API Endpoint
# --------------------------
@app.post("/zenix/chat")
async def chat_endpoint(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    reply = zenix_reply(user_message)
    return JSONResponse({"reply": reply})

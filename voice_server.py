from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import asyncio
import json
from datetime import datetime
import os

# Import your existing agent
from voice_agent import VoiceControlledWebAgent

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global agent instance
agent = None
agent_thread = None
is_agent_running = False
agent_loop = None

class WebSocketVoiceInterface:
    """Modified voice interface that communicates via WebSocket"""
    def __init__(self, socketio):
        self.socketio = socketio
        self.listening = False
        
    def listen(self):
        """Wait for voice command from frontend"""
        return ""
        
    def speak(self, text):
        """Send speech to frontend via WebSocket"""
        self.socketio.emit('agent_speak', {'text': text})
        print(f"🤖 Agent: {text}")
        
    def detect_wake_word(self, text):
        return "agent" in text.lower()

class WebVoiceControlledAgent(VoiceControlledWebAgent):
    """Modified agent that works with WebSocket communication"""
    def __init__(self, socketio):
        super().__init__()
        self.voice = WebSocketVoiceInterface(socketio)
        self.socketio = socketio
        self.command_queue = asyncio.Queue()
        self.running = False
        
    async def process_command(self, command):
        """Process a single command from the frontend"""
        try:
            instruction = command.strip()
            
            self.socketio.emit('log_message', {
                'message': f'⚡ Executing: "{instruction}"',
                'type': 'info'
            })
            
            if "exit" in instruction or "stop" in instruction:
                self.running = False
                return False
                
            # Handle searches
            if await self.handle_search(instruction):
                return True
                
            # Handle open site
            url = self.extract_url_from_instruction(instruction)
            if url:
                self.voice.speak(f"Opening {url}")
                await self.page.goto(url)
                self.socketio.emit('command_success', {'action': 'navigate', 'target': url})
                return True
                
            # Handle scroll commands
            if "scroll down" in instruction:
                await self.page.mouse.wheel(0, 500)
                self.voice.speak("Scrolled down.")
                self.socketio.emit('command_success', {'action': 'scroll', 'direction': 'down'})
                return True
                
            if "scroll up" in instruction:
                await self.page.mouse.wheel(0, -500)
                self.voice.speak("Scrolled up.")
                self.socketio.emit('command_success', {'action': 'scroll', 'direction': 'up'})
                return True
                
            # Handle reload
            if "reload" in instruction or "refresh" in instruction:
                await self.page.reload()
                self.voice.speak("Page reloaded.")
                self.socketio.emit('command_success', {'action': 'reload'})
                return True
                
            # Handle click commands
            if self.is_click_command(instruction):
                success = await self.find_and_click_element(instruction)
                if success:
                    self.socketio.emit('command_success', {'action': 'click', 'target': instruction})
                else:
                    self.socketio.emit('command_error', {'message': 'Could not find element'})
                return success
                
            # Handle typing
            if "type" in instruction and " in " in instruction:
                parts = instruction.split(" in ")
                if len(parts) == 2:
                    text_to_type = parts[0].replace("type", "").strip()
                    target_field = parts[1].strip()
                    
                    if await self.find_and_click_element(f"click on {target_field}"):
                        await asyncio.sleep(0.5)
                        await self.page.keyboard.type(text_to_type)
                        self.voice.speak(f"Typed {text_to_type}")
                        self.socketio.emit('command_success', {'action': 'type', 'text': text_to_type})
                        return True
                        
            # Fallback
            self.voice.speak(f"I heard: {instruction}. Try commands like 'click on button name', 'open website', or 'search something'.")
            return True
            
        except Exception as e:
            error_msg = f"Error executing command: {str(e)}"
            self.socketio.emit('log_message', {'message': error_msg, 'type': 'error'})
            self.voice.speak("Sorry, there was an error executing that command.")
            return False
    
    async def run_agent(self):
        """Main agent loop that processes commands from queue"""
        try:
            await self.setup_browser()
            self.running = True
            self.voice.speak("Agent online. Ready for commands.")
            
            self.socketio.emit('agent_started', {'status': 'success'})
            
            while self.running:
                try:
                    command = await asyncio.wait_for(self.command_queue.get(), timeout=1.0)
                    await self.process_command(command)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    self.socketio.emit('log_message', {
                        'message': f'Error in agent loop: {str(e)}',
                        'type': 'error'
                    })
                    
        except Exception as e:
            self.socketio.emit('agent_error', {'message': str(e)})
        finally:
            if self.browser:
                await self.browser.close()
            self.socketio.emit('agent_stopped', {})

def run_agent_in_thread():
    """Run the agent in a separate thread"""
    global agent, agent_loop
    
    agent_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(agent_loop)
    
    agent = WebVoiceControlledAgent(socketio)
    
    try:
        agent_loop.run_until_complete(agent.run_agent())
    except Exception as e:
        print(f"Error in agent thread: {e}")
        socketio.emit('agent_error', {'message': str(e)})
    finally:
        agent_loop.close()

@app.route('/')
def index():
    """Serve the main HTML page"""
    html_content = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Voice-Controlled Web Agent</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: white;
        }
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .main-panel {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        .control-section {
            padding: 30px;
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            border-bottom: 2px solid #dee2e6;
        }
        .connection-status {
            display: flex;
            justify-content: center;
            margin-bottom: 20px;
            padding: 10px;
            border-radius: 10px;
            font-weight: 600;
        }
        .connection-status.connected {
            background: #d4edda;
            color: #155724;
        }
        .connection-status.disconnected {
            background: #f8d7da;
            color: #721c24;
        }
        .status-display {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }
        .status-indicator {
            display: flex;
            align-items: center;
            gap: 10px;
            font-weight: 600;
        }
        .status-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: #dc3545;
            animation: pulse 2s infinite;
        }
        .status-dot.active {
            background: #28a745;
        }
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        .control-buttons {
            display: flex;
            gap: 15px;
            justify-content: center;
            margin-bottom: 20px;
        }
        .btn {
            padding: 12px 30px;
            border: none;
            border-radius: 25px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }
        .btn-primary {
            background: #007bff;
            color: white;
        }
        .btn-danger {
            background: #dc3545;
            color: white;
        }
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        .voice-input {
            border: 2px solid #e9ecef;
            border-radius: 15px;
            padding: 15px 20px;
            font-size: 1rem;
            width: 100%;
            margin-bottom: 15px;
        }
        .console-section {
            height: 400px;
            background: #1a1a1a;
            color: #00ff00;
            font-family: 'Courier New', monospace;
        }
        .console-header {
            background: #2d2d2d;
            color: white;
            padding: 15px 20px;
            font-weight: 600;
        }
        .console-output {
            height: calc(100% - 60px);
            overflow-y: auto;
            padding: 20px;
            white-space: pre-wrap;
        }
        .log-entry {
            margin-bottom: 5px;
        }
        .log-entry.info { color: #00ff00; }
        .log-entry.warning { color: #ffaa00; }
        .log-entry.error { color: #ff4444; }
        .log-entry.voice { color: #00aaff; }
        .log-entry.success { color: #44ff44; }
        .quick-commands {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-top: 20px;
        }
        .quick-cmd {
            background: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 10px;
            padding: 10px 15px;
            cursor: pointer;
            text-align: center;
        }
        .quick-cmd:hover {
            background: #007bff;
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 Voice Web Agent</h1>
            <p>Intelligent voice-controlled web automation</p>
        </div>
        <div class="main-panel">
            <div class="control-section">
                <div class="connection-status disconnected" id="connectionStatus">
                    🔌 Connecting to server...
                </div>
                <div class="status-display">
                    <div class="status-indicator">
                        <div class="status-dot" id="statusDot"></div>
                        <span id="statusText">Agent Offline</span>
                    </div>
                </div>
                <div class="control-buttons">
                    <button class="btn btn-primary" id="startBtn" disabled>🚀 Start Agent</button>
                    <button class="btn btn-danger" id="stopBtn" disabled>⏹️ Stop Agent</button>
                    <button class="btn btn-primary" id="micBtn" disabled>🎤 Voice Command</button>
                </div>
                <input type="text" class="voice-input" id="textInput" placeholder="Type a command..." disabled>
                <div class="quick-commands">
                    <div class="quick-cmd" data-cmd="open youtube">📺 YouTube</div>
                    <div class="quick-cmd" data-cmd="open google">🔍 Google</div>
                    <div class="quick-cmd" data-cmd="search cats">🐱 Search Cats</div>
                    <div class="quick-cmd" data-cmd="scroll down">⬇️ Scroll Down</div>
                </div>
            </div>
            <div class="console-section">
                <div class="console-header">🖥️ Agent Console</div>
                <div class="console-output" id="consoleOutput">
                    <div class="log-entry info">🤖 Voice Web Agent Console Starting...</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        class VoiceWebAgentClient {
            constructor() {
                this.socket = null;
                this.isConnected = false;
                this.isAgentActive = false;
                this.recognition = null;
                this.synthesis = window.speechSynthesis;
                this.initializeElements();
                this.connectToServer();
                this.setupEventListeners();
                this.initializeSpeechRecognition();
            }

            initializeElements() {
                this.elements = {
                    startBtn: document.getElementById('startBtn'),
                    stopBtn: document.getElementById('stopBtn'),
                    micBtn: document.getElementById('micBtn'),
                    textInput: document.getElementById('textInput'),
                    statusDot: document.getElementById('statusDot'),
                    statusText: document.getElementById('statusText'),
                    connectionStatus: document.getElementById('connectionStatus'),
                    consoleOutput: document.getElementById('consoleOutput')
                };
            }

            connectToServer() {
                try {
                    this.socket = io();
                    
                    this.socket.on('connect', () => {
                        this.isConnected = true;
                        this.updateConnectionStatus(true);
                        this.logToConsole('✅ Connected to server', 'success');
                        this.elements.startBtn.disabled = false;
                    });

                    this.socket.on('disconnect', () => {
                        this.isConnected = false;
                        this.updateConnectionStatus(false);
                        this.logToConsole('❌ Disconnected from server', 'error');
                        this.setAgentOffline();
                    });

                    this.socket.on('agent_started', () => {
                        this.setAgentOnline();
                        this.logToConsole('🚀 Agent started successfully!', 'success');
                    });

                    this.socket.on('agent_stopped', () => {
                        this.setAgentOffline();
                        this.logToConsole('⏹️ Agent stopped', 'warning');
                    });

                    this.socket.on('agent_error', (data) => {
                        this.logToConsole('❌ Agent Error: ' + data.message, 'error');
                        this.setAgentOffline();
                    });

                    this.socket.on('log_message', (data) => {
                        this.logToConsole(data.message, data.type);
                    });

                    this.socket.on('agent_speak', (data) => {
                        this.speak(data.text);
                        this.logToConsole('🤖 Agent: ' + data.text, 'info');
                    });

                    this.socket.on('command_success', (data) => {
                        this.logToConsole('✅ Command executed: ' + data.action, 'success');
                    });

                } catch (error) {
                    this.logToConsole('❌ Connection failed: ' + error.message, 'error');
                }
            }

            setupEventListeners() {
                this.elements.startBtn.addEventListener('click', () => this.startAgent());
                this.elements.stopBtn.addEventListener('click', () => this.stopAgent());
                this.elements.micBtn.addEventListener('click', () => this.startListening());
                
                this.elements.textInput.addEventListener('keypress', (e) => {
                    if (e.key === 'Enter') this.executeTextCommand();
                });

                document.querySelectorAll('.quick-cmd').forEach(cmd => {
                    cmd.addEventListener('click', (e) => {
                        const command = e.target.getAttribute('data-cmd');
                        this.executeCommand(command);
                    });
                });
            }

            initializeSpeechRecognition() {
                if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
                    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                    this.recognition = new SpeechRecognition();
                    this.recognition.continuous = false;
                    this.recognition.interimResults = false;
                    this.recognition.lang = 'en-US';

                    this.recognition.onresult = (event) => {
                        const command = event.results[0][0].transcript;
                        this.logToConsole('🗣️ Heard: "' + command + '"', 'voice');
                        this.executeCommand(command);
                    };

                    this.recognition.onerror = (event) => {
                        this.logToConsole('❌ Speech recognition error: ' + event.error, 'error');
                    };
                }
            }

            updateConnectionStatus(connected) {
                const status = this.elements.connectionStatus;
                if (connected) {
                    status.className = 'connection-status connected';
                    status.textContent = '✅ Connected to server';
                } else {
                    status.className = 'connection-status disconnected';
                    status.textContent = '❌ Disconnected from server';
                }
            }

            setAgentOnline() {
                this.isAgentActive = true;
                this.elements.startBtn.disabled = true;
                this.elements.stopBtn.disabled = false;
                this.elements.micBtn.disabled = false;
                this.elements.textInput.disabled = false;
                this.elements.statusDot.classList.add('active');
                this.elements.statusText.textContent = 'Agent Online';
            }

            setAgentOffline() {
                this.isAgentActive = false;
                this.elements.startBtn.disabled = !this.isConnected;
                this.elements.stopBtn.disabled = true;
                this.elements.micBtn.disabled = true;
                this.elements.textInput.disabled = true;
                this.elements.statusDot.classList.remove('active');
                this.elements.statusText.textContent = 'Agent Offline';
            }

            startAgent() {
                if (!this.isConnected) {
                    this.logToConsole('❌ Not connected to server', 'error');
                    return;
                }
                this.logToConsole('🚀 Starting voice agent...', 'info');
                this.elements.startBtn.disabled = true;
                this.socket.emit('start_agent');
            }

            stopAgent() {
                if (!this.isConnected) return;
                this.logToConsole('⏹️ Stopping voice agent...', 'warning');
                this.socket.emit('stop_agent');
            }

            startListening() {
                if (!this.isAgentActive || !this.recognition) return;
                this.recognition.start();
            }

            executeTextCommand() {
                const command = this.elements.textInput.value.trim();
                if (!command || !this.isAgentActive) return;
                this.executeCommand(command);
                this.elements.textInput.value = '';
            }

            executeCommand(command) {
                if (!this.isAgentActive || !this.isConnected) {
                    this.logToConsole('❌ Agent not active', 'error');
                    return;
                }
                this.logToConsole('⚡ Sending command: "' + command + '"', 'info');
                this.socket.emit('execute_command', { command: command });
            }

            speak(text) {
                if (this.synthesis) {
                    const utterance = new SpeechSynthesisUtterance(text);
                    this.synthesis.speak(utterance);
                }
            }

            logToConsole(message, type = 'info') {
                const timestamp = new Date().toLocaleTimeString();
                const logEntry = document.createElement('div');
                logEntry.className = 'log-entry ' + type;
                logEntry.textContent = '[' + timestamp + '] ' + message;
                this.elements.consoleOutput.appendChild(logEntry);
                this.elements.consoleOutput.scrollTop = this.elements.consoleOutput.scrollHeight;
            }
        }

        document.addEventListener('DOMContentLoaded', () => {
            window.voiceAgentClient = new VoiceWebAgentClient();
        });
    </script>
</body>
</html>
    '''
    return render_template_string(html_content)

@socketio.on('connect')
def handle_connect():
    print("Client connected")
    emit('connected', {'status': 'Connected to agent server'})
    
@socketio.on('disconnect')
def handle_disconnect():
    global agent, is_agent_running
    print("Client disconnected")
    if is_agent_running and agent:
        agent.running = False
        is_agent_running = False

@socketio.on('start_agent')
def handle_start_agent():
    global agent_thread, is_agent_running
    
    if is_agent_running:
        emit('agent_error', {'message': 'Agent is already running'})
        return
        
    try:
        is_agent_running = True
        agent_thread = threading.Thread(target=run_agent_in_thread, daemon=True)
        agent_thread.start()
        
        emit('log_message', {
            'message': '🚀 Starting voice agent...',
            'type': 'success'
        })
        
    except Exception as e:
        is_agent_running = False
        emit('agent_error', {'message': f'Failed to start agent: {str(e)}'})

@socketio.on('stop_agent')
def handle_stop_agent():
    global agent, is_agent_running
    
    if not is_agent_running:
        emit('agent_error', {'message': 'Agent is not running'})
        return
        
    try:
        if agent:
            agent.running = False
        is_agent_running = False
        emit('agent_stopped', {})
        
    except Exception as e:
        emit('agent_error', {'message': f'Error stopping agent: {str(e)}'})

@socketio.on('execute_command')
def handle_execute_command(data):
    global agent, is_agent_running, agent_loop
    
    if not is_agent_running or not agent:
        emit('agent_error', {'message': 'Agent is not running'})
        return
        
    command = data.get('command', '').strip()
    if not command:
        emit('agent_error', {'message': 'Empty command'})
        return
    
    try:
        if agent_loop and not agent_loop.is_closed():
            future = asyncio.run_coroutine_threadsafe(
                agent.command_queue.put(command),
                agent_loop
            )
            future.result(timeout=5.0)
        
        emit('log_message', {
            'message': f'🗣️ Command received: "{command}"',
            'type': 'voice'
        })
        
    except Exception as e:
        emit('agent_error', {'message': f'Error queuing command: {str(e)}'})

if __name__ == '__main__':
    print("🤖 Voice Web Agent Server Starting...")
    print("📡 Server will be available at http://localhost:5000")
    print("🎤 Make sure to allow microphone permissions in your browser")
    
    socketio.run(app, debug=False, host='0.0.0.0', port=5000)